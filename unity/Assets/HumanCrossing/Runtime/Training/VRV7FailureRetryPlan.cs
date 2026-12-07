using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace HumanCrossing.Training
{
    public sealed class VRV7FailureRetryPlan
    {
        public const string Contract = "risk115_failure_retry_v1";
        public const string ArmArg = "--failure-retry-arm=";
        public const string CatalogArg = "--failure-retry-catalog=";
        public const string SeedArg = "--failure-retry-seed=";
        public const int OrdinaryMinSeed = 1000000;
        private const string Collision = "collision";
        private const string OutOfBounds = "out_of_bounds";

        [Serializable]
        public sealed class Entry
        {
            public string outcome;
            public int seed, sourceTrialIndex, poseIndex, routePhase;
        }

        [Serializable]
        private sealed class Catalog
        {
            public string contract, resetCatalogFingerprint;
            public int poseCount;
            public Entry[] entries;
        }

        private readonly Entry[] collisions, bounds;
        private readonly int seed, poseCount;
        private readonly bool retry;

        public VRV7FailureRetryPlan(bool retry, int seed, int poseCount, string fingerprint, string json = null)
        {
            if (seed <= 0 || poseCount != 41 || string.IsNullOrEmpty(fingerprint))
                throw new ArgumentException("Invalid Risk115 failure retry configuration.");
            this.retry = retry;
            this.seed = seed;
            this.poseCount = poseCount;
            if (!retry) return;
            var catalog = JsonUtility.FromJson<Catalog>(json);
            if (catalog == null || catalog.contract != Contract || catalog.resetCatalogFingerprint != fingerprint ||
                catalog.poseCount != poseCount || catalog.entries == null || catalog.entries.Length != 120)
                throw new InvalidOperationException("Wrong failure retry catalogue or reset pose contract.");
            var seen = new HashSet<int>();
            var counts = new int[2, 3];
            var a = new List<Entry>();
            var b = new List<Entry>();
            foreach (var entry in catalog.entries)
            {
                if (entry == null || (entry.outcome != Collision && entry.outcome != OutOfBounds) ||
                    entry.sourceTrialIndex < 1300 || entry.sourceTrialIndex > 2560 ||
                    entry.poseIndex != (entry.sourceTrialIndex - 1) % poseCount ||
                    entry.routePhase != (entry.sourceTrialIndex - 1) % 3 ||
                    IsTestSeed(entry.seed) || !seen.Add(entry.seed))
                    throw new InvalidOperationException("Invalid or duplicate failure retry entry.");
                bool crash = entry.outcome == Collision;
                counts[crash ? 0 : 1, entry.routePhase]++;
                (crash ? a : b).Add(entry);
            }
            foreach (int n in counts)
                if (n != 20) throw new InvalidOperationException("Failure retry catalogue is not balanced by route.");
            collisions = a.ToArray();
            bounds = b.ToArray();
        }

        public Entry Select(int trialIndex)
        {
            if (trialIndex < 1) throw new ArgumentOutOfRangeException(nameof(trialIndex));
            int n = trialIndex - 1;
            int slot = n % 10;
            if (retry && (slot == 1 || slot == 6))
                return collisions[(n / 10 * 2 + (slot == 6 ? 1 : 0)) % collisions.Length];
            if (retry && (slot == 3 || slot == 8))
                return bounds[(n / 10 * 2 + (slot == 8 ? 1 : 0)) % bounds.Length];
            // Common ordinary trials use the same deterministic seeds in both arms.
            uint hash;
            unchecked
            {
                hash = (uint)seed + (uint)trialIndex * 0x9e3779b9u;
                hash = (hash ^ (hash >> 16)) * 0x85ebca6bu;
                hash = (hash ^ (hash >> 13)) * 0xc2b2ae35u;
                hash ^= hash >> 16;
            }
            return new Entry { outcome = "ordinary", seed = OrdinaryMinSeed + (int)(hash % 1000000000u),
                sourceTrialIndex = trialIndex, poseIndex = n % poseCount, routePhase = n % 3 };
        }

        public static VRV7FailureRetryPlan FromArgs(int poseCount, string fingerprint)
        {
            string arm = ReadArg(ArmArg);
            string path = ReadArg(CatalogArg);
            if ((arm != "control" && arm != "retry") || !int.TryParse(ReadArg(SeedArg), out int seed) ||
                (arm == "retry") != !string.IsNullOrWhiteSpace(path))
                throw new InvalidOperationException("Pass an explicit failure retry arm and seed; only retry accepts a catalogue.");
            return new VRV7FailureRetryPlan(arm == "retry", seed, poseCount, fingerprint,
                path == null ? null : File.ReadAllText(path));
        }

        private static bool IsTestSeed(int seed) => (seed >= 31002 && seed <= 31021) || (seed >= 71002 && seed <= 71021);

        private static string ReadArg(string prefix)
        {
            string result = null;
            foreach (string arg in Environment.GetCommandLineArgs())
            {
                if (!arg.StartsWith(prefix, StringComparison.Ordinal)) continue;
                if (result != null) throw new InvalidOperationException("Duplicate " + prefix);
                result = arg.Substring(prefix.Length);
            }
            return result;
        }
    }
}
