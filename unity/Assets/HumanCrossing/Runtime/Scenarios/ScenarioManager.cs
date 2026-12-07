using System;
using System.Collections.Generic;
using HumanCrossing.Configuration;
using HumanCrossing.Player;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Scenarios
{
    public sealed class TrafficVehicle
    {
        public VehicleController Vehicle { get; internal set; }
        public ScenarioSample Sample { get; internal set; }
        public int Index { get; internal set; }
        public VehicleEntryRoute Entry { get; internal set; }
    }

    public struct TrafficVehicleState
    {
        public int index;
        public ScenarioSample sample;
        public Vector3 position;
        public Quaternion rotation;
        public float speed, targetSpeed, acceleration;
        public VehicleMotionState motion;
        public bool conflict;
    }

    [DefaultExecutionOrder(-100)]
    public sealed class ScenarioManager : MonoBehaviour
    {
        [SerializeField] private ScenarioConfig scenarioConfig;
        [SerializeField] private VehicleController sedanPrefab;
        [SerializeField] private VehicleController suvPrefab;
        [SerializeField] private VehicleController truckPrefab;
        [SerializeField] private VehicleController containerTruckPrefab;
        [SerializeField] private Transform vehicleContainer;
        [SerializeField] private PlayerController pedestrian;
        [SerializeField] private float vehicleDespawnZ = -90f;
        [SerializeField, Min(0f)] private float respawnDelaySeconds = 0.75f;
        [Header("Optional branch entry (straight scene stays unchanged)")]
        [SerializeField] private VehicleEntryRoute entryRoute;
        [SerializeField] private float junctionZ = 40f;
        [SerializeField, Min(4f)] private float turnRadius = 12f;
        [SerializeField, Min(.1f)] private float turnSpeedMps = 5f;
        [Header("Continuous multi-vehicle traffic (opt-in)")]
        [SerializeField] private bool continuousTraffic;
        [SerializeField, Min(.25f)] private float spawnIntervalSeconds = 4f;
        [SerializeField, Range(2, 8)] private int maxConcurrentVehicles = 8;
        [SerializeField, Min(1f)] private float minimumTrafficGap = 3f;
        [SerializeField, Min(.5f)] private float followingHeadwaySeconds = 1.5f;
        private readonly List<TrafficVehicle> vehicles = new List<TrafficVehicle>();
        private int junctionOwner;

        private int? commandLineSeed;
        private int baseSeed;
        private int currentTrialIndex;
        private int currentRouteTrialIndex;
        private int vehicleSequence;
        private float nextSpawnAt = float.PositiveInfinity;
        private bool streamActive;
        private VehicleResponseProfile? commandLineResponseProfile;
        private bool remoteReplica;
        private string remoteTrialId;
        private float evaluationObservationSpeedScale;
        private float? firstVehicleFrontEtaForEvaluation;
        private float? firstVehicleFrontEtaForAlphaTraining;

        public ScenarioConfig Config { get { return scenarioConfig; } }
        public float ObservationMaximumSpeedMps => evaluationObservationSpeedScale > 0f
            ? evaluationObservationSpeedScale : (scenarioConfig != null ? scenarioConfig.MaximumVehicleSpeedMps : 22.22f);

        /// <summary>Opt-in evaluation only. Pass a runtime config clone, never edit the shared asset.</summary>
        public void OverrideScenarioForEvaluation(ScenarioConfig runtimeConfig, float observationSpeedScale)
        {
            if (runtimeConfig == null) throw new ArgumentNullException(nameof(runtimeConfig));
            runtimeConfig.ValidateOrThrow();
            scenarioConfig = runtimeConfig;
            evaluationObservationSpeedScale = Mathf.Max(.1f, observationSpeedScale);
        }

        public void RestoreScenarioAfterEvaluation(ScenarioConfig originalConfig)
        {
            scenarioConfig = originalConfig;
            evaluationObservationSpeedScale = 0f;
        }

        public void ConfigureFirstVehicleEtaForEvaluation(float seconds)
        {
            if (float.IsNaN(seconds) || float.IsInfinity(seconds) || seconds < .25f || seconds > 3f)
                throw new ArgumentOutOfRangeException(nameof(seconds), "Expected a near-traffic ETA of 0.25–3 seconds.");
            firstVehicleFrontEtaForEvaluation = seconds;
        }

        internal void ConfigureFirstVehicleEtaForAlphaTraining(float? seconds)
        {
            if (seconds.HasValue && !(seconds.Value >= .25f && seconds.Value <= 3f))
                throw new ArgumentOutOfRangeException(nameof(seconds));
            firstVehicleFrontEtaForAlphaTraining = seconds;
        }
        public VehicleController ActiveVehicle { get; private set; }
        public ScenarioSample ActiveSample { get; private set; }
        public int ActiveVehicleIndex { get; private set; }
        public int VehicleSpawnCount { get; private set; }
        public bool StreamActive { get { return streamActive; } }
        public float RespawnDelaySeconds { get { return respawnDelaySeconds; } }
        public float VehicleDespawnZ => vehicleDespawnZ;
        public VehicleEntryRoute EntryRoute => entryRoute;
        public IReadOnlyList<TrafficVehicle> Vehicles => vehicles;
        public bool ContinuousTraffic => continuousTraffic;
        public float SpawnIntervalSeconds => spawnIntervalSeconds;
        public int MaxConcurrentVehicles => maxConcurrentVehicles;
        public bool AnyVehicleConflict
        {
            get { foreach (var item in vehicles) if (item.Vehicle != null && item.Vehicle.ConflictPredicted) return true; return false; }
        }

        public void ConfigureContinuousTraffic(bool active, float interval = 4f, int capacity = 8)
        {
            continuousTraffic = active;
            spawnIntervalSeconds = Mathf.Max(.25f, interval);
            maxConcurrentVehicles = Mathf.Clamp(capacity, 2, 8);
            if (active && streamActive) nextSpawnAt = Mathf.Min(nextSpawnAt, Time.time + spawnIntervalSeconds);
            if (!active)
            {
                junctionOwner = 0;
                foreach (var item in vehicles) item.Vehicle?.SetTrafficConstraint(float.PositiveInfinity, float.PositiveInfinity);
            }
        }

        public TrafficVehicle GetVehicle(int index) => vehicles.Find(v => v.Index == index);

        public void ConfigureBranchEntry(VehicleEntryRoute entry, float junction = 40f,
            float radius = 12f, float turnSpeed = 5f)
        { entryRoute = entry; junctionZ = junction; turnRadius = Mathf.Max(4f, radius); turnSpeedMps = Mathf.Max(.1f, turnSpeed); }

        public event Action<ScenarioSample, int> VehicleSpawned;
        public event Action<VehicleController, VehicleMotionState>
            VehicleStateChanged;

        private void Awake()
        {
            commandLineSeed = ReadCommandLineSeed();
            commandLineResponseProfile = ReadCommandLineResponseProfile();
        }

        private void Update()
        {
            if (remoteReplica) return;
            if (!streamActive)
            {
                return;
            }

            bool removed = false;
            for (int i = vehicles.Count - 1; i >= 0; i--)
            {
                var v = vehicles[i].Vehicle;
                if (v == null || HasFullyPassedExit(v.transform.position.z, v.Dimensions.length, vehicleDespawnZ))
                {
                    RemoveVehicleAt(i);
                    removed = true;
                }
            }
            if (!continuousTraffic && removed)
                nextSpawnAt = Time.time + respawnDelaySeconds;
            if (Time.time >= nextSpawnAt && (continuousTraffic || vehicles.Count == 0))
            {
                if (vehicles.Count < (continuousTraffic ? maxConcurrentVehicles : 1)) SpawnNextVehicle();
            }
            RefreshFocus();
        }

        private void FixedUpdate()
        {
            if (remoteReplica || !streamActive || !continuousTraffic) return;
            TrafficFlowControl.Update(vehicles, ref junctionOwner, entryRoute != VehicleEntryRoute.Straight,
                junctionZ, turnRadius, minimumTrafficGap, followingHeadwaySeconds);
            RefreshFocus();
        }

        public ScenarioSample PrepareTrial(int trialIndex, int? seedOverride = null, int? routeTrialIndex = null)
        {
            if (remoteReplica) return ActiveSample;
            if (scenarioConfig == null)
            {
                throw new InvalidOperationException("Scenario config is not assigned.");
            }

            if (sedanPrefab == null || suvPrefab == null ||
                truckPrefab == null || containerTruckPrefab == null)
            {
                throw new InvalidOperationException(
                    "All vehicle archetype prefabs must be assigned.");
            }

            StopVehicleStream(true);
            currentTrialIndex = trialIndex;
            currentRouteTrialIndex = routeTrialIndex ?? trialIndex;
            baseSeed = ResolveSeed(trialIndex, seedOverride);
            vehicleSequence = 0;
            VehicleSpawnCount = 0;
            streamActive = true;
            nextSpawnAt = Time.time;
            SpawnNextVehicle();
            return ActiveSample;
        }

        public static bool HasFullyPassedExit(float centerZ, float vehicleLength, float exitZ)
        {
            // Vehicles travel towards -Z; wait until the rear, not just the centre, has left.
            return centerZ + Mathf.Max(0f, vehicleLength) * .5f <= exitZ;
        }

        public void StopVehicleStream(bool destroyActiveVehicle = false)
        {
            streamActive = false;
            nextSpawnAt = float.PositiveInfinity;

            foreach (var item in vehicles)
            {
                if (item.Vehicle == null) continue;
                item.Vehicle.MotionStateChanged -= HandleVehicleStateChanged;
                item.Vehicle.Stop();
            }

            if (destroyActiveVehicle)
            {
                for (int i = vehicles.Count - 1; i >= 0; i--) RemoveVehicleAt(i);
            }
            junctionOwner = 0;
        }

        public void DespawnActiveVehicle()
        {
            if (ActiveVehicle == null)
            {
                return;
            }

            int index = vehicles.FindIndex(v => v.Vehicle == ActiveVehicle);
            if (index >= 0) RemoveVehicleAt(index);
            RefreshFocus();
        }

        /// <summary>Manual single-car test only: replace traffic without resetting trial/agent or vehicle IDs.</summary>
        public bool ReplaceSingleTestVehicle()
        {
            if (remoteReplica || !streamActive || continuousTraffic) return false;
            for (int i = vehicles.Count - 1; i >= 0; i--) RemoveVehicleAt(i);
            SpawnNextVehicle();
            return ActiveVehicle != null;
        }

        private void RemoveVehicleAt(int index)
        {
            var item = vehicles[index];
            if (item.Index == junctionOwner) junctionOwner = 0;
            if (item.Vehicle != null)
            {
                item.Vehicle.MotionStateChanged -= HandleVehicleStateChanged;
                // Deferred destruction must not leave old colliders active after reset.
                item.Vehicle.gameObject.SetActive(false);
                if (Application.isPlaying) Destroy(item.Vehicle.gameObject);
                else DestroyImmediate(item.Vehicle.gameObject);
            }
            if (ActiveVehicle == item.Vehicle) ActiveVehicle = null;
            vehicles.RemoveAt(index);
        }

        public void RefreshFocus()
        {
            TrafficVehicle best = null;
            float bestScore = float.PositiveInfinity;
            float crossingZ = pedestrian != null ? pedestrian.transform.position.z : 0f;
            foreach (var item in vehicles)
            {
                var v = item.Vehicle;
                if (v == null) continue;
                float distance = v.Route != null
                    ? v.Route.DistanceToCrossing - v.RouteDistance + crossingZ
                    : v.transform.position.z - crossingZ;
                // Prefer the next approaching vehicle, not the newest spawned one.
                // Already passed traffic remains a fallback until it leaves the road.
                float score = distance + v.Dimensions.length * .5f >= 0f
                    ? Mathf.Max(0f, distance) / Mathf.Max(1f, v.SpeedMps)
                    : 10000f + Mathf.Abs(distance);
                if (score < bestScore) { best = item; bestScore = score; }
            }
            SetFocus(best);
        }

        private void SetFocus(TrafficVehicle item)
        {
            ActiveVehicle = item != null ? item.Vehicle : null;
            if (item == null) return;
            ActiveSample = item.Sample;
            ActiveVehicleIndex = item.Index;
        }

        public void Configure(
            ScenarioConfig config,
            VehicleController newSedanPrefab,
            VehicleController newSuvPrefab,
            VehicleController newTruckPrefab,
            VehicleController newContainerTruckPrefab,
            Transform container,
            PlayerController newPedestrian = null)
        {
            scenarioConfig = config;
            sedanPrefab = newSedanPrefab;
            suvPrefab = newSuvPrefab;
            truckPrefab = newTruckPrefab;
            containerTruckPrefab = newContainerTruckPrefab;
            vehicleContainer = container;
            pedestrian = newPedestrian;
        }

        private void SpawnNextVehicle()
        {
            int nextIndex = vehicleSequence + 1;
            int vehicleSeed = GetVehicleSeed(baseSeed, nextIndex);
            ScenarioSample generatedSample =
                ScenarioGenerator.Generate(scenarioConfig, vehicleSeed);
            if (commandLineResponseProfile.HasValue)
            {
                generatedSample.vehicleResponseProfile =
                    commandLineResponseProfile.Value;
            }
            VehicleEntryRoute side = ResolveEntry(entryRoute, currentRouteTrialIndex, nextIndex);
            var firstEta = firstVehicleFrontEtaForEvaluation ?? firstVehicleFrontEtaForAlphaTraining;
            if (nextIndex == 1 && firstEta.HasValue)
            {
                // Only the first vehicle is moved. Keep its type, speed and
                // response profile, and preserve later spawn/route rules.
                side = VehicleEntryRoute.Straight;
                generatedSample.spawnDistance = generatedSample.vehicleSpeedMps *
                    firstEta.Value + generatedSample.vehicleDimensions.length * .5f;
                generatedSample.estimatedArrivalSeconds = generatedSample.spawnDistance / generatedSample.vehicleSpeedMps;
            }
            var selectedPrefab = GetPrefab(generatedSample.vehicleArchetype);
            BranchMergeRoute route = side == VehicleEntryRoute.Straight ? null
                : new BranchMergeRoute(side, scenarioConfig.VehicleLaneCenterX, junctionZ, turnRadius,
                    Mathf.Max(10f, generatedSample.spawnDistance - junctionZ), selectedPrefab.GroundOffset, turnSpeedMps);
            Vector3 spawnPosition = route != null ? route.Start : new Vector3(
                scenarioConfig.VehicleLaneCenterX, selectedPrefab.GroundOffset, generatedSample.spawnDistance);
            Vector3 direction = route == null ? Vector3.back : (side == VehicleEntryRoute.FromLeft ? Vector3.right : Vector3.left);
            if (continuousTraffic && !TrafficFlowControl.SpawnIsClear(spawnPosition, direction,
                generatedSample.vehicleDimensions, vehicles, minimumTrafficGap))
            { nextSpawnAt = Time.time + .25f; return; }
            var vehicle = Instantiate(
                selectedPrefab,
                vehicleContainer != null ? vehicleContainer : transform);
            vehicleSequence = nextIndex;
            VehicleSpawnCount = vehicleSequence;
            vehicle.name =
                "Vehicle_Trial_" + currentTrialIndex.ToString("D4") +
                "_" + vehicleSequence.ToString("D2") +
                "_" + generatedSample.vehicleArchetype.ToLogValue();
            vehicle.Initialize(
                spawnPosition,
                generatedSample.vehicleSpeedMps,
                pedestrian,
                generatedSample.vehicleResponseProfile,
                scenarioConfig.ResponseSettings);
            if (route != null)
            {
                vehicle.SetRoute(route);
                var dynamics = vehicle.Dynamics;
                generatedSample.estimatedArrivalSeconds = route.EstimateArrivalSeconds(
                    vehicle.InitialSpeedMps, dynamics.comfortableDecelerationMps2, dynamics.accelerationMps2);
            }
            vehicles.Add(new TrafficVehicle { Vehicle = vehicle, Index = vehicleSequence, Sample = generatedSample, Entry = side });
            RefreshFocus();
            vehicle.MotionStateChanged += HandleVehicleStateChanged;
            nextSpawnAt = continuousTraffic ? Time.time + spawnIntervalSeconds : float.PositiveInfinity;

            Action<ScenarioSample, int> handler = VehicleSpawned;
            if (handler != null)
            {
                handler(generatedSample, vehicleSequence);
            }
        }

        public static VehicleEntryRoute ResolveEntry(VehicleEntryRoute mode, int trial, int index)
        {
            if (mode == VehicleEntryRoute.Mixed)
                return (VehicleEntryRoute)((trial + index - 2) % 3);
            if (mode == VehicleEntryRoute.Alternating)
                return (trial + index) % 2 == 0 ? VehicleEntryRoute.FromLeft : VehicleEntryRoute.FromRight;
            return mode;
        }

        private void HandleVehicleStateChanged(
            VehicleController vehicle,
            VehicleMotionState state)
        {
            Action<VehicleController, VehicleMotionState> handler =
                VehicleStateChanged;
            if (handler != null)
            {
                handler(vehicle, state);
            }
        }

        private VehicleController GetPrefab(VehicleArchetype archetype)
        {
            switch (archetype)
            {
                case VehicleArchetype.Suv:
                    return suvPrefab;
                case VehicleArchetype.Truck:
                    return truckPrefab;
                case VehicleArchetype.ContainerTruck:
                    return containerTruckPrefab;
                default:
                    return sedanPrefab;
            }
        }

        public static int GetVehicleSeed(int trialSeed, int vehicleIndex)
        {
            if (vehicleIndex < 1)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(vehicleIndex),
                    "Vehicle index must start at one.");
            }

            return unchecked(trialSeed + ((vehicleIndex - 1) * 104729));
        }

        public void SetRemoteReplica(bool active)
        {
            StopVehicleStream(true);
            remoteReplica = active;
            remoteTrialId = null;
        }

        public void ApplyRemoteVehicle(string trialId, bool present, int index,
            ScenarioSample sample, Vector3 position, Quaternion rotation,
            float speed, float targetSpeed, float acceleration,
            VehicleMotionState motion, bool conflict)
        {
            if (!remoteReplica) return;
            ApplyRemoteVehicles(trialId, index, present ? new[] { new TrafficVehicleState {
                index = index, sample = sample, position = position, rotation = rotation, speed = speed,
                targetSpeed = targetSpeed, acceleration = acceleration, motion = motion, conflict = conflict
            } } : Array.Empty<TrafficVehicleState>(), 1f);
        }

        public TrafficVehicleState[] CaptureTraffic()
        {
            var states = new List<TrafficVehicleState>(vehicles.Count);
            foreach (var item in vehicles)
            {
                var v = item.Vehicle;
                if (v == null) continue;
                states.Add(new TrafficVehicleState { index = item.Index, sample = item.Sample,
                    position = v.transform.position, rotation = v.transform.rotation, speed = v.SpeedMps,
                    targetSpeed = v.TargetSpeedMps, acceleration = v.CurrentAccelerationMps2,
                    motion = v.MotionState, conflict = v.ConflictPredicted });
            }
            return states.ToArray();
        }

        public void ApplyRemoteVehicles(string trialId, int focusIndex, TrafficVehicleState[] states, float blend)
        {
            if (!remoteReplica || states == null || states.Length > 8) return;
            if (remoteTrialId != trialId)
                for (int i = vehicles.Count - 1; i >= 0; i--) RemoveVehicleAt(i);
            remoteTrialId = trialId;
            var present = new HashSet<int>();
            foreach (var state in states) present.Add(state.index);
            for (int i = vehicles.Count - 1; i >= 0; i--)
                if (!present.Contains(vehicles[i].Index)) RemoveVehicleAt(i);
            foreach (var state in states)
            {
                var item = GetVehicle(state.index);
                if (item != null && item.Vehicle.Archetype != state.sample.vehicleArchetype)
                { RemoveVehicleAt(vehicles.IndexOf(item)); item = null; }
                bool existed = item != null;
                if (!existed)
                {
                    var v = Instantiate(GetPrefab(state.sample.vehicleArchetype), vehicleContainer != null ? vehicleContainer : transform);
                    v.name = "RemoteVehicle_" + state.index;
                    v.Initialize(state.position, state.sample.vehicleSpeedMps, null, state.sample.vehicleResponseProfile, Config.ResponseSettings);
                    foreach (Collider c in v.GetComponentsInChildren<Collider>()) c.enabled = false;
                    item = new TrafficVehicle { Vehicle = v, Index = state.index };
                    vehicles.Add(item);
                }
                item.Sample = state.sample;
                var vehicle = item.Vehicle;
                vehicle.ApplyRemoteState(existed ? Vector3.Lerp(vehicle.transform.position, state.position, blend) : state.position,
                    existed ? Quaternion.Slerp(vehicle.transform.rotation, state.rotation, blend) : state.rotation,
                    state.speed, state.targetSpeed, state.acceleration, state.motion, state.conflict);
                VehicleSpawnCount = Mathf.Max(VehicleSpawnCount, state.index);
            }
            SetFocus(GetVehicle(focusIndex) ?? (vehicles.Count > 0 ? vehicles[0] : null));
        }

        private int ResolveSeed(int trialIndex, int? seedOverride)
        {
            if (seedOverride.HasValue)
            {
                return seedOverride.Value;
            }

            if (commandLineSeed.HasValue)
            {
                return unchecked(commandLineSeed.Value + trialIndex);
            }

            if (scenarioConfig.UseFixedSeed)
            {
                return unchecked(scenarioConfig.FixedSeed + trialIndex);
            }

            return unchecked(
                Environment.TickCount ^
                (trialIndex * 486187739) ^
                (int)DateTime.UtcNow.Ticks);
        }

        private static int? ReadCommandLineSeed()
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                const string prefix = "--seed=";
                if (!arguments[i].StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                int parsedSeed;
                if (int.TryParse(arguments[i].Substring(prefix.Length), out parsedSeed))
                {
                    return parsedSeed;
                }
            }

            return null;
        }

        private static VehicleResponseProfile? ReadCommandLineResponseProfile()
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                const string prefix = "--vehicleProfile=";
                if (!arguments[i].StartsWith(
                    prefix,
                    StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                if (VehicleResponseCatalog.TryParseProfile(
                    arguments[i].Substring(prefix.Length),
                    out VehicleResponseProfile profile))
                {
                    return profile;
                }
            }

            return null;
        }
    }
}
