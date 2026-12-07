using System;
using UnityEngine;

namespace HumanCrossing.Vehicle
{
    public enum VehicleResponseProfile
    {
        NonReactive = 0,
        SlowDown = 1,
        YieldStop = 2,
        EmergencyBrake = 3
    }

    public enum VehicleMotionState
    {
        Cruising = 0,
        SlowingDown = 1,
        YieldBraking = 2,
        EmergencyBraking = 3,
        Stopped = 4,
        Resuming = 5
    }

    [Serializable]
    public struct VehicleResponseSettings
    {
        public float lookaheadSeconds;
        public float safetyTimeGapSeconds;
        public float emergencyTriggerSeconds;
        public float clearanceDelaySeconds;
        public float stopBufferMeters;
        public float slowDownFactor;
        public float minimumSlowSpeedMps;
        public float pedestrianRadiusMeters;
        public float laneSafetyMarginMeters;

        public static VehicleResponseSettings Default
        {
            get
            {
                return new VehicleResponseSettings
                {
                    lookaheadSeconds = 4f,
                    safetyTimeGapSeconds = 0.75f,
                    emergencyTriggerSeconds = 1.25f,
                    clearanceDelaySeconds = 0.75f,
                    stopBufferMeters = 1.5f,
                    slowDownFactor = 0.4f,
                    minimumSlowSpeedMps = 3f,
                    pedestrianRadiusMeters = 0.4f,
                    laneSafetyMarginMeters = 0.25f
                };
            }
        }

        public void ValidateOrThrow()
        {
            if (lookaheadSeconds <= 0f || safetyTimeGapSeconds < 0f ||
                emergencyTriggerSeconds <= 0f || clearanceDelaySeconds < 0f ||
                stopBufferMeters < 0f || slowDownFactor <= 0f ||
                slowDownFactor >= 1f || minimumSlowSpeedMps < 0f ||
                pedestrianRadiusMeters < 0f || laneSafetyMarginMeters < 0f)
            {
                throw new InvalidOperationException(
                    "Vehicle response settings contain invalid values.");
            }
        }
    }

    public struct VehicleDynamics
    {
        public readonly float comfortableDecelerationMps2;
        public readonly float emergencyDecelerationMps2;
        public readonly float accelerationMps2;

        public VehicleDynamics(
            float comfortableDeceleration,
            float emergencyDeceleration,
            float acceleration)
        {
            comfortableDecelerationMps2 = comfortableDeceleration;
            emergencyDecelerationMps2 = emergencyDeceleration;
            accelerationMps2 = acceleration;
        }
    }

    public static class VehicleResponseCatalog
    {
        public static VehicleDynamics GetDynamics(VehicleArchetype archetype)
        {
            switch (archetype)
            {
                case VehicleArchetype.Suv:
                    return new VehicleDynamics(3f, 7f, 2f);
                case VehicleArchetype.Truck:
                    return new VehicleDynamics(2f, 5f, 1.2f);
                case VehicleArchetype.ContainerTruck:
                    return new VehicleDynamics(2f, 4f, 0.8f);
                default:
                    return new VehicleDynamics(3f, 8f, 2f);
            }
        }

        public static string ToLogValue(this VehicleResponseProfile profile)
        {
            switch (profile)
            {
                case VehicleResponseProfile.SlowDown:
                    return "slow_down";
                case VehicleResponseProfile.YieldStop:
                    return "yield_stop";
                case VehicleResponseProfile.EmergencyBrake:
                    return "emergency_brake";
                default:
                    return "non_reactive";
            }
        }

        public static string ToLogValue(this VehicleMotionState state)
        {
            switch (state)
            {
                case VehicleMotionState.SlowingDown:
                    return "slowing_down";
                case VehicleMotionState.YieldBraking:
                    return "yield_braking";
                case VehicleMotionState.EmergencyBraking:
                    return "emergency_braking";
                case VehicleMotionState.Stopped:
                    return "stopped";
                case VehicleMotionState.Resuming:
                    return "resuming";
                default:
                    return "cruising";
            }
        }

        public static bool TryParseProfile(
            string value,
            out VehicleResponseProfile profile)
        {
            string normalized = (value ?? string.Empty)
                .Trim()
                .Replace("-", "_")
                .ToLowerInvariant();
            switch (normalized)
            {
                case "slow":
                case "slow_down":
                    profile = VehicleResponseProfile.SlowDown;
                    return true;
                case "yield":
                case "yield_stop":
                    profile = VehicleResponseProfile.YieldStop;
                    return true;
                case "emergency":
                case "emergency_brake":
                    profile = VehicleResponseProfile.EmergencyBrake;
                    return true;
                case "nonreactive":
                case "non_reactive":
                    profile = VehicleResponseProfile.NonReactive;
                    return true;
                default:
                    profile = VehicleResponseProfile.NonReactive;
                    return false;
            }
        }
    }
}
