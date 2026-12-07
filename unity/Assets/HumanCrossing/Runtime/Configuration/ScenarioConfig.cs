using System;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Configuration
{
    [CreateAssetMenu(
        fileName = "ScenarioConfig",
        menuName = "Human Crossing/Scenario Config")]
    public sealed class ScenarioConfig : ScriptableObject
    {
        [Header("Identity")]
        [SerializeField] private string scenarioId = "SC_URBAN_STRESS";

        [Header("Vehicle randomization")]
        [SerializeField, Min(0.1f)] private float minimumVehicleSpeedMps = 5.56f;
        [SerializeField, Min(0.1f)] private float maximumVehicleSpeedMps = 22.22f;
        [SerializeField, Min(1f)] private float minimumSpawnDistance = 80f;
        [SerializeField, Min(1f)] private float maximumSpawnDistance = 120f;
        [SerializeField] private float vehicleLaneCenterX = -2f;

        [Header("Vehicle response profiles")]
        [SerializeField, Min(0f)] private float nonReactiveWeight = 40f;
        [SerializeField, Min(0f)] private float slowDownWeight = 20f;
        [SerializeField, Min(0f)] private float yieldStopWeight = 20f;
        [SerializeField, Min(0f)] private float emergencyBrakeWeight = 20f;
        [SerializeField] private bool forceVehicleResponseProfile;
        [SerializeField] private VehicleResponseProfile forcedResponseProfile =
            VehicleResponseProfile.NonReactive;

        [Header("Vehicle response thresholds")]
        [SerializeField, Min(0.1f)] private float responseLookaheadSeconds = 4f;
        [SerializeField, Min(0f)] private float responseSafetyTimeGapSeconds = 0.75f;
        [SerializeField, Min(0.1f)] private float emergencyTriggerSeconds = 1.25f;
        [SerializeField, Min(0f)] private float responseClearanceDelaySeconds = 0.75f;
        [SerializeField, Min(0f)] private float vehicleStopBufferMeters = 1.5f;
        [SerializeField, Range(0.05f, 0.95f)] private float slowDownFactor = 0.4f;
        [SerializeField, Min(0f)] private float minimumSlowSpeedMps = 3f;
        [SerializeField, Min(0f)] private float pedestrianRadiusMeters = 0.4f;
        [SerializeField, Min(0f)] private float laneSafetyMarginMeters = 0.25f;

        [Header("Trial")]
        [SerializeField, Min(1f)] private float timeoutSeconds = 30f;
        [SerializeField] private bool useFixedSeed;
        [SerializeField] private int fixedSeed = 12345;

        public string ScenarioId { get { return scenarioId; } }
        public float MinimumVehicleSpeedMps { get { return minimumVehicleSpeedMps; } }
        public float MaximumVehicleSpeedMps { get { return maximumVehicleSpeedMps; } }
        public float MinimumSpawnDistance { get { return minimumSpawnDistance; } }
        public float MaximumSpawnDistance { get { return maximumSpawnDistance; } }
        public float VehicleLaneCenterX { get { return vehicleLaneCenterX; } }
        public bool ForceVehicleResponseProfile { get { return forceVehicleResponseProfile; } }
        public VehicleResponseProfile ForcedResponseProfile { get { return forcedResponseProfile; } }
        public float NonReactiveWeight { get { return nonReactiveWeight; } }
        public float SlowDownWeight { get { return slowDownWeight; } }
        public float YieldStopWeight { get { return yieldStopWeight; } }
        public float EmergencyBrakeWeight { get { return emergencyBrakeWeight; } }
        public VehicleResponseSettings ResponseSettings
        {
            get
            {
                return new VehicleResponseSettings
                {
                    lookaheadSeconds = responseLookaheadSeconds,
                    safetyTimeGapSeconds = responseSafetyTimeGapSeconds,
                    emergencyTriggerSeconds = emergencyTriggerSeconds,
                    clearanceDelaySeconds = responseClearanceDelaySeconds,
                    stopBufferMeters = vehicleStopBufferMeters,
                    slowDownFactor = slowDownFactor,
                    minimumSlowSpeedMps = minimumSlowSpeedMps,
                    pedestrianRadiusMeters = pedestrianRadiusMeters,
                    laneSafetyMarginMeters = laneSafetyMarginMeters
                };
            }
        }
        public float TimeoutSeconds { get { return timeoutSeconds; } }
        public bool UseFixedSeed { get { return useFixedSeed; } }
        public int FixedSeed { get { return fixedSeed; } }

        public void ValidateOrThrow()
        {
            if (string.IsNullOrWhiteSpace(scenarioId))
            {
                throw new InvalidOperationException("Scenario ID must not be empty.");
            }

            if (minimumVehicleSpeedMps <= 0f ||
                maximumVehicleSpeedMps < minimumVehicleSpeedMps)
            {
                throw new InvalidOperationException("Vehicle speed range is invalid.");
            }

            if (minimumSpawnDistance <= 0f ||
                maximumSpawnDistance < minimumSpawnDistance)
            {
                throw new InvalidOperationException("Spawn distance range is invalid.");
            }

            if (timeoutSeconds <= 0f)
            {
                throw new InvalidOperationException("Trial timeout must be positive.");
            }

            if (nonReactiveWeight < 0f || slowDownWeight < 0f ||
                yieldStopWeight < 0f || emergencyBrakeWeight < 0f ||
                nonReactiveWeight + slowDownWeight + yieldStopWeight +
                emergencyBrakeWeight <= 0f)
            {
                throw new InvalidOperationException(
                    "Vehicle response profile weights are invalid.");
            }

            ResponseSettings.ValidateOrThrow();
        }

        public void Configure(
            string id,
            float minimumSpeed,
            float maximumSpeed,
            float minimumDistance,
            float maximumDistance,
            float laneCenterX,
            float timeout,
            bool fixedSeedEnabled,
            int seed)
        {
            scenarioId = id;
            minimumVehicleSpeedMps = minimumSpeed;
            maximumVehicleSpeedMps = maximumSpeed;
            minimumSpawnDistance = minimumDistance;
            maximumSpawnDistance = maximumDistance;
            vehicleLaneCenterX = laneCenterX;
            timeoutSeconds = timeout;
            useFixedSeed = fixedSeedEnabled;
            fixedSeed = seed;
            ValidateOrThrow();
        }

        public VehicleResponseProfile SelectResponseProfile(double unitRoll)
        {
            if (forceVehicleResponseProfile)
            {
                return forcedResponseProfile;
            }

            float total = nonReactiveWeight + slowDownWeight +
                          yieldStopWeight + emergencyBrakeWeight;
            float roll = Mathf.Clamp01((float)unitRoll) * total;
            if (roll < nonReactiveWeight)
            {
                return VehicleResponseProfile.NonReactive;
            }

            roll -= nonReactiveWeight;
            if (roll < slowDownWeight)
            {
                return VehicleResponseProfile.SlowDown;
            }

            roll -= slowDownWeight;
            if (roll < yieldStopWeight)
            {
                return VehicleResponseProfile.YieldStop;
            }

            return VehicleResponseProfile.EmergencyBrake;
        }

        public void ConfigureVehicleResponses(
            float newNonReactiveWeight,
            float newSlowDownWeight,
            float newYieldStopWeight,
            float newEmergencyBrakeWeight,
            bool forceProfile = false,
            VehicleResponseProfile forcedProfile =
                VehicleResponseProfile.NonReactive)
        {
            nonReactiveWeight = newNonReactiveWeight;
            slowDownWeight = newSlowDownWeight;
            yieldStopWeight = newYieldStopWeight;
            emergencyBrakeWeight = newEmergencyBrakeWeight;
            forceVehicleResponseProfile = forceProfile;
            forcedResponseProfile = forcedProfile;
            ValidateOrThrow();
        }
    }
}
