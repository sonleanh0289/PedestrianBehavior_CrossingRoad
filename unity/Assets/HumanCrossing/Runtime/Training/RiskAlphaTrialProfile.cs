using System;
using System.Globalization;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using Unity.MLAgents;
using UnityEngine;

namespace HumanCrossing.Training
{
    [DisallowMultipleComponent, RequireComponent(typeof(PedestrianAgent))]
    public sealed class RiskAlphaTrialProfile : MonoBehaviour
    {
        public const int DefaultSeed = 24680;
        public const int BlockSize = 9;
        public const float MaxEntryPenalty = .35f;
        public const string FixedAlphaArgument = "--risk-alpha-fixed=";
        [SerializeField] private TrialManager trial;
        [SerializeField] private ScenarioManager scenario;

        private PedestrianAgent agent;
        private float? fixedAlpha;
        private bool entrySeen;
        private float? pendingRisk;
        public float Alpha { get; private set; } = PedestrianRiskAlphaObservationV7.DefaultAlpha;
        public float LastEntryPenalty { get; private set; }

        public void Configure(TrialManager trialManager, ScenarioManager scenarioManager)
        {
            trial = trialManager;
            scenario = scenarioManager;
        }

        public static (float alpha, float? nearEta) Select(int trialIndex, int seed = DefaultSeed)
        {
            if (trialIndex < 1) throw new ArgumentOutOfRangeException(nameof(trialIndex));
            int block = (trialIndex - 1) / BlockSize;
            int position = (trialIndex - 1) % BlockSize;
            var rng = new System.Random(unchecked(seed + block * 16777619));
            var order = new[] { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
            for (int i = order.Length - 1; i > 0; --i)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
            int cell = order[position];
            float alpha = cell < 3 ? .2f : cell < 6 ? .5f : .8f;
            // One near and two ordinary cases per level. Independent of the
            // scene RNG and not the fixed Common100 evaluation ETA list.
            float? nearEta = cell % 3 == 2 ? .55f + (float)rng.NextDouble() * 2.3f : null;
            // Give the three near slots their own independent ETA draws.
            if (nearEta.HasValue)
                for (int j = 0; j < cell / 3; ++j)
                    nearEta = .55f + (float)rng.NextDouble() * 2.3f;
            return (alpha, nearEta);
        }

        public static float EntryPenalty(float alpha, float risk, bool observedCoverage)
        {
            if (!PedestrianRiskAlphaObservationV7.IsValidAlpha(alpha) ||
                !PedestrianRiskAlphaObservationV7.IsValidAlpha(risk) || !observedCoverage) return 0f;
            float tolerance = .2f + .6f * alpha;
            return -MaxEntryPenalty * Mathf.Clamp01((risk - tolerance) / (1f - tolerance));
        }

        private void Awake()
        {
            agent = GetComponent<PedestrianAgent>();
            if (!agent.UsesRiskToleranceAlpha || trial == null || scenario == null)
                throw new InvalidOperationException("Risk116 variable alpha requires a matching agent, trial and scenario.");
            string flag = Array.Find(Environment.GetCommandLineArgs(), a => a.StartsWith(FixedAlphaArgument, StringComparison.Ordinal));
            if (flag == null) return;
            if (!float.TryParse(flag.Substring(FixedAlphaArgument.Length), NumberStyles.Float,
                    CultureInfo.InvariantCulture, out float value) || !PedestrianRiskAlphaObservationV7.IsValidAlpha(value))
                throw new ArgumentException("Risk116 evaluation alpha must be between 0 and 1.");
            fixedAlpha = value;
            Alpha = value;
        }

        private void OnEnable()
        {
            if (trial == null) return;
            trial.TrialPreparing += OnTrialPreparing;
            trial.CrossingStarted += OnCrossingStarted;
        }

        private void OnDisable()
        {
            if (trial != null)
            {
                trial.TrialPreparing -= OnTrialPreparing;
                trial.CrossingStarted -= OnCrossingStarted;
            }
            if (scenario != null) scenario.ConfigureFirstVehicleEtaForAlphaTraining(null);
        }

        private void OnTrialPreparing(int index)
        {
            var plan = fixedAlpha.HasValue ? (fixedAlpha.Value, (float?)null) : Select(index);
            Alpha = plan.Item1;
            scenario.ConfigureFirstVehicleEtaForAlphaTraining(plan.Item2);
            entrySeen = false;
            pendingRisk = null;
            LastEntryPenalty = 0f;
            Debug.Log(FormattableString.Invariant(
                $"RISK116_ALPHA trial={index} alpha={Alpha:R} near_eta={plan.Item2?.ToString("R", CultureInfo.InvariantCulture) ?? "none"} evaluation={fixedAlpha.HasValue}"));
            if (Academy.IsInitialized && Academy.Instance.IsCommunicatorOn)
            {
                Academy.Instance.StatsRecorder.Add("Alpha/Trial Profile", Alpha);
                Academy.Instance.StatsRecorder.Add("Alpha/Near Trial", plan.Item2.HasValue ? 1f : 0f);
            }
        }

        internal void Observe(float[] observation)
        {
            if (entrySeen || fixedAlpha.HasValue || trial.State != TrialState.Running) return;
            const int risk = PedestrianRiskObservationV7.RiskIndex;
            // Latest observation before the physical RoadEntryTrigger. Do not
            // keep an older valid forecast if the latest coverage is unknown.
            pendingRisk = observation[risk + 1] > .5f ? observation[risk] : null;
        }

        private void OnCrossingStarted()
        {
            if (entrySeen) return;
            entrySeen = true;
            if (fixedAlpha.HasValue) return;
            LastEntryPenalty = EntryPenalty(Alpha, pendingRisk.GetValueOrDefault(), pendingRisk.HasValue);
            if (LastEntryPenalty != 0f) agent.AddReward(LastEntryPenalty);
            if (Academy.IsInitialized && Academy.Instance.IsCommunicatorOn)
            {
                var stats = Academy.Instance.StatsRecorder;
                stats.Add("Alpha/Entry Penalty", LastEntryPenalty);
                stats.Add("Alpha/Entry Coverage", pendingRisk.HasValue ? 1f : 0f);
                stats.Add("Alpha/Entry Time " + Alpha.ToString("0.0", CultureInfo.InvariantCulture), trial.ElapsedSeconds);
            }
            if (LastEntryPenalty != 0f)
                Debug.Log(FormattableString.Invariant(
                    $"RISK116_ALPHA_ENTRY trial={trial.CurrentContext?.trialId} alpha={Alpha:R} risk={pendingRisk:R} penalty={LastEntryPenalty:R}"));
        }
    }
}
