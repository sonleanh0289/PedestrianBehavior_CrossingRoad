using UnityEngine;

namespace HumanCrossing.Vehicle
{
    /// <summary>Bounded swept-footprint prediction along the actual curved route.</summary>
    public static class BranchRouteConflictPredictor
    {
        public static VehicleConflictAssessment Assess(BranchMergeRoute route, float distance,
            float speed, float cruise, float deceleration, VehicleDimensions size,
            Vector3 pedestrian, Vector3 pedestrianVelocity, VehicleResponseSettings settings,
            float actualSpeed = -1f)
        {
            var result = new VehicleConflictAssessment {
                vehicleEntrySeconds = float.PositiveInfinity, vehicleExitSeconds = float.PositiveInfinity,
                pedestrianEntrySeconds = float.PositiveInfinity, pedestrianExitSeconds = float.PositiveInfinity,
                frontDistanceMeters = float.PositiveInfinity, availableStoppingDistanceMeters = float.PositiveInfinity
            };
            float step = .1f, travel = distance;
            int steps = Mathf.CeilToInt(Mathf.Min(15f, settings.lookaheadSeconds) / step);
            // Include a time-gap buffer on either side of the pedestrian path.
            float radius = settings.pedestrianRadiusMeters + settings.laneSafetyMarginMeters +
                new Vector2(pedestrianVelocity.x, pedestrianVelocity.z).magnitude * settings.safetyTimeGapSeconds;
            for (int i = 0; i <= steps; i++)
            {
                float t = i * step;
                route.Evaluate(travel, out Vector3 center, out Vector3 forward);
                Vector3 delta = pedestrian + pedestrianVelocity * t - center;
                Vector3 lateral = Vector3.Cross(Vector3.up, forward);
                float projected = Vector3.Dot(delta, forward);
                bool overlaps = Mathf.Abs(projected) <= size.length * .5f + radius + speed * step * .5f &&
                    Mathf.Abs(Vector3.Dot(delta, lateral)) <= size.width * .5f + radius;
                if (overlaps)
                {
                    if (!result.conflictPredicted)
                    {
                        result.conflictPredicted = true;
                        result.vehicleEntrySeconds = result.pedestrianEntrySeconds = t;
                        result.frontDistanceMeters = Mathf.Max(0f, travel - distance - size.length * .5f);
                        result.availableStoppingDistanceMeters = result.frontDistanceMeters - settings.stopBufferMeters;
                        float brakingSpeed = actualSpeed >= 0f ? actualSpeed : speed;
                        result.requiredDecelerationMps2 = result.availableStoppingDistanceMeters > .001f
                            ? brakingSpeed * brakingSpeed / (2f * result.availableStoppingDistanceMeters) : float.PositiveInfinity;
                    }
                    result.vehicleExitSeconds = result.pedestrianExitSeconds = t + step;
                }
                // Prediction assumes current speed, never accelerates a stopped/yielding car.
                travel += Mathf.Min(speed, route.SpeedLimit(travel, cruise, deceleration)) * step;
            }
            return result;
        }
    }
}
