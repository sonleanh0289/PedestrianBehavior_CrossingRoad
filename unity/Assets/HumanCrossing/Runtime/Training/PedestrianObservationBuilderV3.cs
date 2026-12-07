using System;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    public static class PedestrianObservationBuilderV3
    {
        public const int ObservationSize = 32;
        public const string SchemaId = "vehicle_hands32_v3";
        public const string BehaviorName = "PedestrianVehicleHands32";
        public static float[] Build(PlayerController player, TrialManager trial, ScenarioManager scenario, Transform goal)
        {
            var extended = PedestrianObservationBuilderV2.Build(player, trial, scenario, goal);
            var result = new float[ObservationSize];
            Array.Copy(extended, 0, result, 0, 24);
            Array.Copy(extended, 27, result, 24, 8);
            return result;
        }
        public static bool AreFinite(float[] values)
        {
            if (values == null || values.Length != ObservationSize) return false;
            foreach (float x in values) if (float.IsNaN(x) || float.IsInfinity(x)) return false;
            return true;
        }
    }
}
