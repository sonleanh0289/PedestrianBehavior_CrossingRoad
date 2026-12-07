using System;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    // Identical physical channels in train/test; never reads a tracked/predicted hand.
    public static class PedestrianObservationBuilderV5
    {
        public const int ObservationSize = 24;
        public const int ActionSize = 8;
        public const string BehaviorName = "PedestrianSafetyHandsV5";
        public const string SchemaId = "physical24_hands8_v5";
        public static float[] Build(PlayerController player, TrialManager trial, ScenarioManager scenario, Transform goal)
        {
            var result = new float[ObservationSize];
            Array.Copy(PedestrianObservationBuilderV2.Build(player, trial, scenario, goal, false), result, ObservationSize);
            return result;
        }
        public static bool AreFinite(float[] values)
        {
            if (values == null || values.Length != ObservationSize) return false;
            foreach (float value in values) if (float.IsNaN(value) || float.IsInfinity(value)) return false;
            return true;
        }
    }
}
