using UnityEngine;

namespace HumanCrossing.Player
{
    public static class PicoTrackingMath
    {
        public static float ResolveBodyTurnDegrees(float stickX, float dt, float deadZone, float degreesPerSecond)
        {
            if (float.IsNaN(stickX) || float.IsInfinity(stickX) || !(dt > 0f) ||
                float.IsInfinity(dt) || !(deadZone >= 0f && deadZone < 1f) ||
                !(degreesPerSecond > 0f) || float.IsInfinity(degreesPerSecond)) return 0f;
            float amount = Mathf.Clamp01((Mathf.Abs(stickX) - deadZone) / (1f - deadZone));
            // Avoid a proxy turn jump after a paused or dropped frame.
            return Mathf.Sign(stickX) * amount * degreesPerSecond * Mathf.Min(dt, .05f);
        }

        /// <summary>Yaw-only alignment: current physical look direction becomes the virtual crossing direction.</summary>
        public static bool TryResolveRecenterYaw(Quaternion headRotation, Vector3 crossingForward, out Quaternion alignment)
        {
            alignment = Quaternion.identity;
            if (!ValidRotation(headRotation) || !Finite(crossingForward)) return false;
            Vector3 target = Vector3.ProjectOnPlane(crossingForward, Vector3.up);
            if (target.sqrMagnitude < .0001f) return false;
            Vector3 forward = Vector3.ProjectOnPlane(headRotation.normalized * Vector3.forward, Vector3.up);
            // Pitch straight up/down must not lose yaw or add roll to the scene.
            if (forward.sqrMagnitude < .0001f)
            {
                Vector3 right = Vector3.ProjectOnPlane(headRotation.normalized * Vector3.right, Vector3.up);
                forward = Vector3.Cross(right, Vector3.up);
            }
            if (forward.sqrMagnitude < .0001f) return false;
            // An explicit up axis also handles opposite directions (180 degrees)
            // without FromToRotation choosing a pitch/roll axis.
            alignment = Quaternion.AngleAxis(
                Vector3.SignedAngle(forward.normalized, target.normalized, Vector3.up), Vector3.up);
            return ValidRotation(alignment);
        }
        public static Vector3 ResolveEyeLocalPosition(float eyeHeight, float forwardOffset, Quaternion headRotation, float heightOffset = 0f)
        {
            Vector3 forward = Vector3.ProjectOnPlane(headRotation * Vector3.forward,Vector3.up);
            if (forward.sqrMagnitude < 0.0001f) forward = Vector3.forward;
            return Vector3.up*(eyeHeight+heightOffset) + forward.normalized*Mathf.Max(0f,forwardOffset);
        }
        public static bool TryResolveControllerPose(Vector3 worldHead, Quaternion trackingToWorld,
            Vector3 trackedHead, Vector3 trackedHand, Quaternion trackedRotation,
            out Vector3 position, out Quaternion rotation)
        {
            position = Vector3.zero; rotation = Quaternion.identity;
            if (!Finite(worldHead) || !Finite(trackedHead) || !Finite(trackedHand) ||
                !ValidRotation(trackingToWorld) || !ValidRotation(trackedRotation)) return false;
            // HMD/body displacement can use gain=2, but arm offsets remain 1:1.
            Vector3 offset = trackedHand - trackedHead;
            if (offset.sqrMagnitude > 9f) return false;
            position = worldHead + trackingToWorld.normalized * offset;
            rotation = (trackingToWorld.normalized * trackedRotation.normalized).normalized;
            return true;
        }
        public static Vector3 ResolveElbow(Vector3 shoulder, Vector3 wrist, Vector3 forward, bool left)
        {
            Vector3 span = wrist - shoulder;
            Vector3 outward = Vector3.Cross(Vector3.up, forward).normalized * (left ? -1f : 1f);
            Vector3 hint = Vector3.down + outward * 0.4f - forward * 0.15f;
            Vector3 bend = Vector3.ProjectOnPlane(hint, span.normalized);
            if (bend.sqrMagnitude < 0.0001f) bend = Vector3.ProjectOnPlane(Vector3.forward, span.normalized);
            return (shoulder + wrist) * 0.5f + bend.normalized * Mathf.Min(0.18f, span.magnitude * 0.3f);
        }
        /// <summary>Reach-limited two-bone IK with an explicit, stable bend plane.</summary>
        public static bool TrySolveArm(Vector3 shoulder, Vector3 target, Vector3 hint,
            float upperLength, float lowerLength, out Vector3 elbow, out Vector3 wrist, out Vector3 normal)
        {
            elbow = wrist = shoulder; normal = Vector3.up;
            if (!Finite(shoulder) || !Finite(target) || !Finite(hint) ||
                !Finite(upperLength) || !Finite(lowerLength) || upperLength <= 0.01f || lowerLength <= 0.01f) return false;
            Vector3 direction = target - shoulder;
            if (direction.sqrMagnitude < 0.000001f) return false;
            // Avoid fully straight/folded singularities, where the elbow pole can flip.
            float distance = Mathf.Clamp(direction.magnitude, Mathf.Abs(upperLength-lowerLength)+0.005f,
                upperLength+lowerLength-0.005f);
            direction.Normalize();
            Vector3 bend = Vector3.ProjectOnPlane(hint-shoulder, direction);
            if (bend.sqrMagnitude < 0.000001f) bend = Vector3.ProjectOnPlane(Vector3.down, direction);
            if (bend.sqrMagnitude < 0.000001f) bend = Vector3.ProjectOnPlane(Vector3.forward, direction);
            bend.Normalize();
            float along = (upperLength*upperLength-lowerLength*lowerLength+distance*distance)/(2f*distance);
            float height = Mathf.Sqrt(Mathf.Max(0f,upperLength*upperLength-along*along));
            elbow = shoulder + direction*along + bend*height;
            wrist = shoulder + direction*distance;
            normal = Vector3.Cross(bend,direction).normalized;
            return Finite(elbow) && Finite(wrist) && normal.sqrMagnitude > 0.9f;
        }
        public static bool Finite(Vector3 v) { return Finite(v.x) && Finite(v.y) && Finite(v.z); }
        public static bool Finite(float v) { return !float.IsNaN(v) && !float.IsInfinity(v); }
        public static bool ValidRotation(Quaternion q)
        {
            if (!Finite(q.x) || !Finite(q.y) || !Finite(q.z) || !Finite(q.w)) return false;
            float norm = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
            return norm > 0.5f && norm < 1.5f;
        }
    }

    public struct PicoButtonPresses { public bool primary, secondary; }

    /// <summary>One event per press, no phantom press on device reconnect while held.</summary>
    public sealed class PicoButtonEdges
    {
        private bool initialized, wasPrimary, wasSecondary;
        private ulong deviceId;
        public PicoButtonPresses Sample(bool valid, ulong id, bool primary, bool secondary)
        {
            if (!valid) { Reset(); return default; }
            if (!initialized || deviceId != id)
            {
                initialized = true; deviceId = id; wasPrimary = primary; wasSecondary = secondary;
                return default;
            }
            var result = new PicoButtonPresses { primary = primary && !wasPrimary, secondary = secondary && !wasSecondary };
            wasPrimary = primary; wasSecondary = secondary;
            return result;
        }
        public void Reset() { initialized = false; wasPrimary = false; wasSecondary = false; deviceId = 0; }
    }
}
