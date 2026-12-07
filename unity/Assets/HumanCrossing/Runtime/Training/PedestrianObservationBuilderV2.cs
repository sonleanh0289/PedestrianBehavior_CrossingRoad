using System;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Opt-in vehicle scalars + heading/steering + tracked hands. Legacy25 is unchanged.</summary>
    public static class PedestrianObservationBuilderV2
    {
        public const int ObservationSize = 35;
        public const string SchemaId = "vehicle_hands35_v2";
        public const string BehaviorName = "PedestrianVehicleHands35";
        public const float DistanceScaleMeters = 160f;
        public const float SteeringScaleDegrees = 40f;
        public const float HandScaleMeters = 2f;

        public static float[] Build(PlayerController player, TrialManager trial,
            ScenarioManager scenario, Transform goal, bool includeHands = true)
        {
            var values = new float[ObservationSize];
            if (player == null) return values;
            var legacy = PedestrianObservationBuilder.Build(player, trial, scenario, goal);
            Array.Copy(legacy, 0, values, 0, 11);
            // Preserve the old speed/TTC/size/type/index values, shifted one slot.
            Array.Copy(legacy, 15, values, 14, 10);
            var car = scenario != null ? scenario.ActiveVehicle : null;
            if (car != null)
            {
                Vector3 delta = car.transform.position - player.transform.position;
                Vector3 relativeVelocity = car.Velocity - player.CurrentVelocity;
                ComputeVehicleScalars(delta, relativeVelocity, out float distance,
                    out float closingSpeed, out float relativeSpeed);
                float relativeSpeedScale = Mathf.Max(1f, scenario.ObservationMaximumSpeedMps + 5f);
                values[11] = Mathf.Clamp01(distance / DistanceScaleMeters);
                values[12] = Signed(closingSpeed / relativeSpeedScale);
                values[13] = Mathf.Clamp01(relativeSpeed / relativeSpeedScale);
                values[24] = Signed(car.SteeringAngle / SteeringScaleDegrees);
                // Cars in this project travel along local -Z, NOT transform.forward.
                // Heading remains meaningful at rest; never infer it from speed.
                Vector3 heading = car.transform.rotation * Vector3.back;
                heading.y = 0f;
                heading.Normalize();
                values[25] = Signed(heading.x);
                values[26] = Signed(heading.z);
            }
            if (!includeHands) return values;
            var hands = player.GetComponent<PicoControllerTeleop>();
            if (hands != null && hands.isActiveAndEnabled)
            {
                hands.RefreshHandsForLogging();
                WriteHand(values, 27, 33, player.transform, hands.LeftTracked, hands.LeftPosition);
                WriteHand(values, 30, 34, player.transform, hands.RightTracked, hands.RightPosition);
            }
            return values;
        }

        public static void ComputeVehicleScalars(Vector3 delta, Vector3 relativeVelocity,
            out float distance, out float closingSpeed, out float relativeSpeed)
        {
            delta.y = 0f; relativeVelocity.y = 0f;
            distance = delta.magnitude;
            relativeSpeed = relativeVelocity.magnitude;
            closingSpeed = distance > 1e-5f ? -Vector3.Dot(delta / distance, relativeVelocity) : 0f;
        }

        private static void WriteHand(float[] values, int offset, int flag, Transform root,
            bool tracked, Vector3 world)
        {
            if (!tracked) return; // No stale poses when tracking is missing.
            Vector3 local = root.InverseTransformPoint(world);
            if (!Finite(local.x) || !Finite(local.y) || !Finite(local.z)) return;
            values[offset] = Signed(local.x / HandScaleMeters);
            values[offset + 1] = Signed(local.y / HandScaleMeters);
            values[offset + 2] = Signed(local.z / HandScaleMeters);
            values[flag] = 1f;
        }

        public static bool AreFinite(float[] values)
        {
            if (values == null || values.Length != ObservationSize) return false;
            foreach (float value in values) if (!Finite(value)) return false;
            return true;
        }
        private static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
        private static float Signed(float value) => Mathf.Clamp(value, -1f, 1f);
    }
}
