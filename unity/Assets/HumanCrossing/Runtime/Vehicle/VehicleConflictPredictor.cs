using UnityEngine;

namespace HumanCrossing.Vehicle
{
    public struct VehicleConflictAssessment
    {
        public bool conflictPredicted;
        public float vehicleEntrySeconds;
        public float vehicleExitSeconds;
        public float pedestrianEntrySeconds;
        public float pedestrianExitSeconds;
        public float frontDistanceMeters;
        public float availableStoppingDistanceMeters;
        public float requiredDecelerationMps2;
    }

    public static class VehicleConflictPredictor
    {
        private const float MinimumSpeed = 0.0001f;

        public static VehicleConflictAssessment Assess(
            Vector3 vehiclePosition,
            float vehicleSpeedMps,
            VehicleDimensions vehicleDimensions,
            Vector3 pedestrianPosition,
            Vector3 pedestrianVelocity,
            VehicleResponseSettings settings)
        {
            float corridorHalfWidth =
                (vehicleDimensions.width * 0.5f) +
                settings.pedestrianRadiusMeters +
                settings.laneSafetyMarginMeters;
            float corridorMinimumX = vehiclePosition.x - corridorHalfWidth;
            float corridorMaximumX = vehiclePosition.x + corridorHalfWidth;

            bool pedestrianWillOccupy = TryGetPedestrianOccupancy(
                pedestrianPosition.x,
                pedestrianVelocity.x,
                corridorMinimumX,
                corridorMaximumX,
                out float pedestrianEntry,
                out float pedestrianExit);

            float frontZ = vehiclePosition.z - (vehicleDimensions.length * 0.5f);
            float rearZ = vehiclePosition.z + (vehicleDimensions.length * 0.5f);
            float frontDistance = frontZ - pedestrianPosition.z;
            float rearDistance = rearZ - pedestrianPosition.z;
            float availableStoppingDistance =
                frontDistance - settings.stopBufferMeters;
            float requiredDeceleration = availableStoppingDistance > 0.0001f
                ? (vehicleSpeedMps * vehicleSpeedMps) /
                  (2f * availableStoppingDistance)
                : float.PositiveInfinity;

            VehicleConflictAssessment assessment =
                new VehicleConflictAssessment
                {
                    pedestrianEntrySeconds = pedestrianEntry,
                    pedestrianExitSeconds = pedestrianExit,
                    frontDistanceMeters = frontDistance,
                    availableStoppingDistanceMeters = availableStoppingDistance,
                    requiredDecelerationMps2 = requiredDeceleration,
                    vehicleEntrySeconds = float.PositiveInfinity,
                    vehicleExitSeconds = float.PositiveInfinity
                };

            if (!pedestrianWillOccupy || rearDistance < 0f)
            {
                return assessment;
            }

            if (vehicleSpeedMps <= MinimumSpeed)
            {
                if (frontDistance <= 0f && rearDistance >= 0f)
                {
                    assessment.vehicleEntrySeconds = 0f;
                    assessment.vehicleExitSeconds = float.PositiveInfinity;
                    assessment.conflictPredicted = true;
                }

                return assessment;
            }

            float vehicleEntry = Mathf.Max(0f, frontDistance / vehicleSpeedMps);
            float vehicleExit = Mathf.Max(0f, rearDistance / vehicleSpeedMps);
            assessment.vehicleEntrySeconds = vehicleEntry;
            assessment.vehicleExitSeconds = vehicleExit;

            float expandedPedestrianEntry = Mathf.Max(
                0f,
                pedestrianEntry - settings.safetyTimeGapSeconds);
            float expandedPedestrianExit = float.IsPositiveInfinity(
                pedestrianExit)
                ? float.PositiveInfinity
                : pedestrianExit + settings.safetyTimeGapSeconds;
            assessment.conflictPredicted =
                vehicleEntry <= settings.lookaheadSeconds &&
                vehicleEntry <= expandedPedestrianExit &&
                vehicleExit >= expandedPedestrianEntry;
            return assessment;
        }

        private static bool TryGetPedestrianOccupancy(
            float positionX,
            float velocityX,
            float minimumX,
            float maximumX,
            out float entrySeconds,
            out float exitSeconds)
        {
            entrySeconds = float.PositiveInfinity;
            exitSeconds = float.PositiveInfinity;
            bool inside = positionX >= minimumX && positionX <= maximumX;
            if (inside)
            {
                entrySeconds = 0f;
                if (Mathf.Abs(velocityX) <= MinimumSpeed)
                {
                    return true;
                }

                float exitBoundary = velocityX > 0f ? maximumX : minimumX;
                exitSeconds = Mathf.Max(
                    0f,
                    (exitBoundary - positionX) / velocityX);
                return true;
            }

            if (positionX < minimumX && velocityX > MinimumSpeed)
            {
                entrySeconds = (minimumX - positionX) / velocityX;
                exitSeconds = (maximumX - positionX) / velocityX;
                return true;
            }

            if (positionX > maximumX && velocityX < -MinimumSpeed)
            {
                entrySeconds = (maximumX - positionX) / velocityX;
                exitSeconds = (minimumX - positionX) / velocityX;
                return true;
            }

            return false;
        }
    }
}
