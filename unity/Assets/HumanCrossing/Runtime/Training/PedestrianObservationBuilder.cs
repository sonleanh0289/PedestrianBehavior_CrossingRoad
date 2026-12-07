using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using HumanCrossing.Utils;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>
    /// Single source of truth for the vector observed by ML-Agents and written
    /// to decision-aligned training logs.
    /// </summary>
    public static class PedestrianObservationBuilder
    {
        public const int ObservationSize = 25;

        public static float[] Build(
            PlayerController player,
            TrialManager trialManager,
            ScenarioManager scenarioManager,
            Transform goalTransform)
        {
            float[] values = new float[ObservationSize];
            if (player == null)
            {
                return values;
            }

            Vector3 position = player.transform.position;
            Vector3 goalDelta = goalTransform != null
                ? goalTransform.position - position
                : Vector3.zero;
            Vector3 facing = player.FacingDirection;
            Vector3 playerVelocity = player.CurrentVelocity;
            float timeout = scenarioManager != null &&
                            scenarioManager.Config != null
                ? scenarioManager.Config.TimeoutSeconds
                : 30f;
            float elapsed = trialManager != null
                ? trialManager.ElapsedSeconds
                : 0f;

            values[0] = ClampSigned(position.x / 6f);
            values[1] = ClampSigned(position.z / 50f);
            values[2] = ClampSigned(goalDelta.x / 12f);
            values[3] = ClampSigned(goalDelta.z / 50f);
            values[4] = ClampSigned(facing.x);
            values[5] = ClampSigned(facing.z);
            values[6] = ClampSigned(playerVelocity.x / 5f);
            values[7] = ClampSigned(playerVelocity.z / 5f);
            values[8] = Mathf.Clamp01(elapsed / Mathf.Max(1f, timeout));
            values[9] = player.IsMovingBackward ? 1f : 0f;

            VehicleController vehicle = scenarioManager != null
                ? scenarioManager.ActiveVehicle
                : null;
            if (vehicle == null)
            {
                return values;
            }

            Vector3 relativePosition = vehicle.transform.position - position;
            relativePosition.y = 0f;
            Vector3 relativeVelocity = vehicle.Velocity - playerVelocity;
            relativeVelocity.y = 0f;
            float ttc = vehicle.Route != null ? vehicle.CalculateTtc(position, playerVelocity)
                : TtcUtility.Calculate(relativePosition, relativeVelocity);
            float maximumSpeed = scenarioManager.ObservationMaximumSpeedMps;
            VehicleDimensions dimensions = vehicle.Dimensions;

            values[10] = 1f;
            values[11] = ClampSigned(relativePosition.x / 12f);
            values[12] = ClampSigned(relativePosition.z / 80f);
            values[13] = ClampSigned(relativeVelocity.x / maximumSpeed);
            values[14] = ClampSigned(relativeVelocity.z / maximumSpeed);
            values[15] = Mathf.Clamp01(vehicle.SpeedMps / maximumSpeed);
            values[16] = float.IsInfinity(ttc)
                ? 1f
                : Mathf.Clamp01(ttc / 10f);
            values[17] = Mathf.Clamp01(dimensions.width / 2.5f);
            values[18] = Mathf.Clamp01(dimensions.height / 3.8f);
            values[19] = Mathf.Clamp01(dimensions.length / 12f);

            int archetype = Mathf.Clamp(
                (int)vehicle.Archetype,
                0,
                VehicleArchetypeCatalog.ArchetypeCount - 1);
            values[20 + archetype] = 1f;
            values[24] = Mathf.Clamp01(
                scenarioManager.ActiveVehicleIndex / 10f);
            return values;
        }

        public static bool AreFinite(float[] values)
        {
            if (values == null || values.Length != ObservationSize)
            {
                return false;
            }

            for (int i = 0; i < values.Length; i++)
            {
                if (float.IsNaN(values[i]) || float.IsInfinity(values[i]))
                {
                    return false;
                }
            }

            return true;
        }

        private static float ClampSigned(float value)
        {
            return Mathf.Clamp(value, -1f, 1f);
        }
    }
}
