using UnityEngine;

namespace HumanCrossing.Player
{
    public static class LocomotionResolver
    {
        private const float InputThreshold = 0.001f;
        private const float CrossingRecoverySeconds = 0.30f;
        private const float CrossingRecoveryMinSpeed = 0.15f;
        private const float OpposingFacingX = -0.30f;
        private const float MeasuredFacingMinimumSpeed = .10f;
        private const float MeasuredFacingHoldSeconds = .12f;

        // Non-backward heading changes need evidence of actual motion. A
        // command alone (or drifting on one frame) must not turn a waiting body.
        public struct MeasuredFacingEvidence
        {
            private float movingSeconds;
            private Vector3 netDisplacement;

            public bool TryUpdate(Vector3 requested, Vector3 displacement, float dt, out Vector3 facing)
            {
                requested.y = 0f;
                displacement.y = 0f;
                facing = Vector3.zero;
                if (!(dt > 0f && !float.IsInfinity(dt) &&
                    displacement.magnitude >= MeasuredFacingMinimumSpeed * dt &&
                    Vector3.Dot(requested.normalized, displacement.normalized) >= .5f))
                {
                    this = default;
                    return false;
                }

                // Do not combine evidence taken from opposing directions.
                if (Vector3.Dot(netDisplacement, displacement) < 0f) this = default;
                movingSeconds += dt;
                netDisplacement += displacement;
                if (movingSeconds < MeasuredFacingHoldSeconds) return false;
                if (netDisplacement.magnitude >= MeasuredFacingMinimumSpeed * movingSeconds)
                    facing = netDisplacement.normalized;
                this = default;
                return facing != Vector3.zero;
            }
        }

        public static Vector3 ResolveDesiredVelocity(
            Vector2 velocityCommand,
            Vector3 facingDirection,
            float forwardSpeed,
            float backwardSpeed,
            out bool isMovingBackward)
        {
            Vector2 command = Vector2.ClampMagnitude(velocityCommand, 1f);
            float magnitude = command.magnitude;
            if (magnitude <= InputThreshold)
            {
                isMovingBackward = false;
                return Vector3.zero;
            }

            Vector3 direction = new Vector3(command.x, 0f, command.y).normalized;
            Vector3 facing = FlattenAndNormalize(facingDirection);
            isMovingBackward =
                Vector3.Dot(direction, facing) < -InputThreshold;
            float speedLimit = isMovingBackward
                ? Mathf.Max(0f, backwardSpeed)
                : Mathf.Max(0f, forwardSpeed);
            return direction * (magnitude * speedLimit);
        }

        // Risk115 Rear2's crossing direction is world +X. Recover from being
        // stuck facing away, not from a deliberate -X retreat while facing +X.
        public static bool ShouldRecoverCrossingFacing(
            Vector3 requestedVelocity, Vector3 actualVelocity, Vector3 facing,
            float deltaTime, ref float forwardSeconds)
        {
            requestedVelocity.y = 0f;
            actualVelocity.y = 0f;
            facing.y = 0f;
            if (!(deltaTime > 0f && !float.IsInfinity(deltaTime) &&
                requestedVelocity.x >= CrossingRecoveryMinSpeed &&
                actualVelocity.x >= CrossingRecoveryMinSpeed &&
                facing.x <= OpposingFacingX &&
                Vector3.Dot(requestedVelocity, facing) < 0f &&
                Vector3.Dot(actualVelocity, facing) < 0f))
            {
                forwardSeconds = 0f;
                return false;
            }

            forwardSeconds += deltaTime;
            if (forwardSeconds < CrossingRecoverySeconds) return false;
            forwardSeconds = 0f;
            return true;
        }

        public static Vector3 FlattenAndNormalize(Vector3 direction)
        {
            Vector3 planar = new Vector3(direction.x, 0f, direction.z);
            return planar.sqrMagnitude > InputThreshold * InputThreshold
                ? planar.normalized
                : Vector3.right;
        }
    }
}
