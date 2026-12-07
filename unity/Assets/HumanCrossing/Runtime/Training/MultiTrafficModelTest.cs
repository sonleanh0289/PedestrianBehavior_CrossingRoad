using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using HumanCrossing.Configuration;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using HumanCrossing.Vehicle;
using Unity.MLAgents.Demonstrations;
using Unity.MLAgents.Policies;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Opt-in, local inference only; attach in the dedicated test scene.</summary>
    [DefaultExecutionOrder(-200)]
    public sealed class MultiTrafficModelTest : MonoBehaviour
    {
        [SerializeField] private ScenarioManager scenario;
        [SerializeField] private TrialManager trial;
        [SerializeField] private PedestrianAgent agent;
        [SerializeField] private PlayerController player;
        [SerializeField] private CrossingRewardBase reward;
        [Header("Session - local inference, never training")]
        [SerializeField] private bool autoStart;
        [SerializeField, Min(1)] private int episodes = 20;
        [SerializeField] private int seed = 24680;
        [SerializeField] private bool deterministic = true;
        [SerializeField] private bool forceNonReactive = true;
        [SerializeField] private VehicleEntryRoute routes = VehicleEntryRoute.Straight;
        [SerializeField] private TrafficTestProfile[] profiles = TrafficTestProfile.Defaults();
        [Header("Optional human driver (straight route, one vehicle at a time)")]
        [SerializeField] private bool humanDrivesVehicle;
        [Tooltip("Manual-driver observation: log each failed attempt and retry; the target counts successful crossings.")]
        [SerializeField] private bool restartFailedTrials;
        [SerializeField] private TrafficTestProfile humanDriverProfile = new TrafficTestProfile {
            name = "HumanDriver", minimumKmh = 30f, maximumKmh = 30f,
            minimumSpawnMeters = 35f, maximumSpawnMeters = 35f, intervalSeconds = 5f, capacity = 2 };
        [Tooltip("Optional label for the checkpoint/run; model asset name is recorded separately.")]
        [SerializeField] private string modelRunLabel;
        [SerializeField] private bool interactionSuite;

        private ScenarioConfig originalConfig, runtimeConfig;
        private BehaviorParameters behavior;
        private TrafficTestMotionStats motion;
        private TrafficInteractionStats interaction;
        private string evaluationOutput;
        private int peakVehicles;
        private float minimumObservedSpeed, maximumObservedSpeed, savedTimeScale = 1f;
        private string status = "Ready - choose a model on Pedestrian / Behavior Parameters";
        private bool subscribed;
        private UnityEngine.Object activeModel;
        private VehicleEntryRoute sessionRoutes;
        private bool episodeUnfinished;
        public bool Running { get; private set; }
        public string OutputPath { get; private set; }
        public TrafficTestReport Report { get; private set; }
        public TrafficTestProfile CurrentProfile { get; private set; }
        public event Action SessionEnded;
        public bool HumanDriverMode => Running && Report != null ? Report.human_drives_vehicle : humanDrivesVehicle;

        public void ConfigureInteractionSuite()
        {
            if (Running) throw new InvalidOperationException("Stop the test before changing its suite");
            profiles = InteractionTestSuite.Profiles(); episodes = InteractionTestSuite.EpisodeCount;
            seed = InteractionTestSuite.BaseSeed; routes = VehicleEntryRoute.Straight;
            forceNonReactive = false; deterministic = true; autoStart = false; humanDrivesVehicle = false;
            interactionSuite = true;
        }

        public void SetEvaluationOutput(string path)
        {
            if (Running) throw new InvalidOperationException("Cannot change output during a session");
            if (File.Exists(path)) throw new IOException("Never overwrite an evaluation");
            evaluationOutput = Path.GetFullPath(path);
        }

        private void Awake()
        {
            Resolve();
            if (scenario == null || trial == null || agent == null || player == null || reward == null)
            { status = "Missing scene references"; enabled = false; return; }
            originalConfig = scenario.Config;
            runtimeConfig = Instantiate(originalConfig);
            runtimeConfig.name = originalConfig.name + " (runtime multi-traffic test)";
            scenario.OverrideScenarioForEvaluation(runtimeConfig, originalConfig.MaximumVehicleSpeedMps);
            behavior = agent.GetComponent<BehaviorParameters>();
            // Prevent keyboard fallback even when a trainer happens to be running.
            if (behavior.Model != null) behavior.BehaviorType = BehaviorType.InferenceOnly;
            else agent.enabled = false;
            foreach (var component in FindObjectsByType<MonoBehaviour>(FindObjectsSortMode.None))
            {
                if (component.gameObject.scene != gameObject.scene) continue;
                string type = component.GetType().Name;
                if (type == "PedestrianFirstPersonView" || type == "PicoControllerTeleop" ||
                    type == "CrossingLanSync" || type == "ExpertDemonstrationCapture" ||
                    type == "EvaluationRunController" || type == "RawReplayController") component.enabled = false;
            }
            foreach (var recorder in FindObjectsByType<DemonstrationRecorder>(FindObjectsSortMode.None))
                if (recorder.gameObject.scene == gameObject.scene) { recorder.Record = false; recorder.enabled = false; }
            player.SetRoomScaleControl(false);
        }

        private void OnEnable()
        {
            if (trial == null || agent == null || reward == null || subscribed) return;
            trial.TrialPreparing += PrepareTrial;
            reward.EpisodeFinished += Finished;
            agent.DecisionSampled += Decision;
            subscribed = true;
        }

        private IEnumerator Start()
        {
            // Let the ordinary scene initialize, then discard its setup-only trial.
            yield return null;
            if (autoStart) StartRun(); else Freeze();
        }

        public void StartRun()
        {
            if (Running) return;
            if (behavior == null || behavior.Model == null)
            { status = "No model: assign .onnx to Pedestrian / Behavior Parameters / Model"; Freeze(); return; }
            var driver = GetComponent<HumanVehicleTestDriver>();
            if (humanDrivesVehicle && (driver == null || !driver.isActiveAndEnabled))
            { status = "Human driver component is missing or disabled"; return; }
            TrafficTestProfile[] selectedProfiles = humanDrivesVehicle ? new[] { humanDriverProfile } : profiles;
            if (selectedProfiles == null || selectedProfiles.Length == 0) { status = "Add at least one speed profile"; return; }
            try
            {
                foreach (var profile in selectedProfiles) profile.Validate();
                foreach (var profile in selectedProfiles)
                    if (profile.initialFrontArrivalSeconds > 0f && (humanDrivesVehicle || routes != VehicleEntryRoute.Straight))
                        throw new ArgumentException("Front-arrival profiles require automatic straight-route traffic");
                if (humanDrivesVehicle && (float.IsNaN(driver.MaximumSpeedKmh) || float.IsInfinity(driver.MaximumSpeedKmh) || driver.MaximumSpeedKmh <= 0f))
                    throw new ArgumentException("Driver maximum speed must be a finite positive number");
                if (humanDrivesVehicle && humanDriverProfile.maximumKmh > driver.MaximumSpeedKmh)
                    throw new ArgumentException("Initial vehicle speed exceeds the driver's maximum speed");
            }
            catch (Exception error) { status = error.Message; return; }
            Report = new TrafficTestReport {
                model_asset = behavior.Model.name, model_run_label = modelRunLabel,
                scene = gameObject.scene.name, target = Mathf.Max(1, episodes), base_seed = seed,
                deterministic = deterministic, force_non_reactive = humanDrivesVehicle || forceNonReactive,
                routes = (humanDrivesVehicle ? VehicleEntryRoute.Straight : routes).ToString(),
                human_drives_vehicle = humanDrivesVehicle,
                manual_steering_enabled = humanDrivesVehicle && driver.AllowSteering,
                success_only_completion = trial.SuccessOnlyCompletion,
                timeout_disabled = trial.TimeoutDisabled,
                restart_failed_trials = humanDrivesVehicle && restartFailedTrials,
                human_driver_maximum_kmh = humanDrivesVehicle ? driver.MaximumSpeedKmh : 0f,
                observation_speed_scale_mps = originalConfig.MaximumVehicleSpeedMps,
                timeout_seconds = originalConfig.TimeoutSeconds,
                reward_type = reward.GetType().Name, status = "Running" };
            if (Report.success_only_completion)
                Report.measurement_notes += " SUCCESS-ONLY OBSERVATION: no timeout/failure termination; terminal collision counts are not safety metrics. timeout_seconds is retained for observation normalization, not enforced.";
            if (Report.manual_steering_enabled)
                Report.measurement_notes += " Manual A/D bicycle steering enabled; Straight describes spawn route only, not the human-driven trajectory.";
            if (Report.timeout_disabled && !Report.success_only_completion)
                Report.measurement_notes += " No timeout; timeout_seconds is retained for observation normalization only.";
            if (Report.restart_failed_trials)
                Report.measurement_notes += " Failed attempts are logged and automatically retried. completed counts all attempts; target counts successful crossings. Not a fixed-attempt benchmark.";
            Report.interaction_suite_version = interactionSuite ? InteractionTestSuite.Version : 0;
            if (interactionSuite)
            {
                if (Report.target != 20 || selectedProfiles.Length != 5)
                    throw new InvalidOperationException("Interaction v1 requires five profiles and twenty episodes");
                Report.case_seeds = new int[20];
                for (int i=0;i<20;i++) Report.case_seeds[i] = InteractionTestSuite.SeedForEpisode(i,runtimeConfig);
            }
            Report.environment_safety_version = FindAnyObjectByType<CrossingTaskSafety>() != null ? CrossingTaskSafety.Version : 0;
            Report.profiles = Array.ConvertAll(selectedProfiles, profile => profile.Copy());
            activeModel = behavior.Model;
            sessionRoutes = humanDrivesVehicle ? VehicleEntryRoute.Straight : routes;
            episodeUnfinished = false;
            string root = Application.isEditor ? Path.GetFullPath(Path.Combine(Application.dataPath, "../TestResults/ModelTrafficTests"))
                : Path.Combine(Application.persistentDataPath, "ModelTrafficTests");
            OutputPath = evaluationOutput ?? Path.Combine(root, DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff") + "_" + Guid.NewGuid().ToString("N").Substring(0, 8), "summary.json");
            if (File.Exists(OutputPath)) throw new IOException("Never overwrite a test report");
            Directory.CreateDirectory(Path.GetDirectoryName(OutputPath));
            savedTimeScale = Time.timeScale;
            Time.timeScale = 1f;
            status = "Running";
            // A completed session freezes the Agent before it can consume the
            // terminal signal. Do not let that stale signal reset the new trial.
            reward.ConsumePendingReward();
            reward.AcknowledgeEpisodeEnd();
            trial.enabled = true; player.enabled = true;
            behavior.DeterministicInference = deterministic;
            behavior.BehaviorType = BehaviorType.InferenceOnly;
            agent.enabled = true;
            agent.SetModel(behavior.BehaviorName, behavior.Model, InferenceDevice.Burst);
            Running = true;
            int resetVersion = player.ResetVersion;
            agent.EndEpisode();
            if (resetVersion == player.ResetVersion) trial.RequestReset();
            Save();
        }

        public void StopRun()
        {
            if (!Running) return;
            Running = false;
            status = "Stopped (partial results saved)";
            Report.status = "Stopped";
            Freeze(); SessionEnded?.Invoke(); Save(); Time.timeScale = savedTimeScale;
        }

        private void PrepareTrial(int unusedTrialIndex)
        {
            if (!Running) return;
            if (episodeUnfinished) Report.aborted_trials++;
            episodeUnfinished = true;
            status = "Running";
            CurrentProfile = Report.profiles[Report.completed % Report.profiles.Length];
            int evaluationSeed = Report.interaction_suite_version > 0 ? Report.case_seeds[Report.completed]
                : unchecked(Report.base_seed + Report.completed);
            runtimeConfig.Configure("MODEL_TEST_" + CurrentProfile.name,
                CurrentProfile.minimumKmh / 3.6f, CurrentProfile.maximumKmh / 3.6f,
                CurrentProfile.minimumSpawnMeters, CurrentProfile.maximumSpawnMeters,
                originalConfig.VehicleLaneCenterX, Report.timeout_seconds, false, Report.base_seed);
            if (CurrentProfile.initialFrontArrivalSeconds > 0f)
            {
                var first = ScenarioGenerator.Generate(runtimeConfig, evaluationSeed);
                float distance = CurrentProfile.ResolveInitialSpawnDistance(first);
                runtimeConfig.Configure("INTERACTION_V1_" + CurrentProfile.name,
                    first.vehicleSpeedMps, first.vehicleSpeedMps, distance, distance,
                    originalConfig.VehicleLaneCenterX, Report.timeout_seconds, false, Report.base_seed);
            }
            bool forceResponse = CurrentProfile.overrideVehicleResponse || Report.force_non_reactive || originalConfig.ForceVehicleResponseProfile;
            var response = CurrentProfile.overrideVehicleResponse ? CurrentProfile.vehicleResponse
                : Report.force_non_reactive ? VehicleResponseProfile.NonReactive : originalConfig.ForcedResponseProfile;
            runtimeConfig.ConfigureVehicleResponses(originalConfig.NonReactiveWeight, originalConfig.SlowDownWeight,
                originalConfig.YieldStopWeight, originalConfig.EmergencyBrakeWeight,
                forceResponse, response);
            scenario.ConfigureBranchEntry(sessionRoutes);
            scenario.ConfigureContinuousTraffic(!Report.human_drives_vehicle, CurrentProfile.intervalSeconds, CurrentProfile.capacity);
            trial.SetNextEvaluationSeed(evaluationSeed);
            motion = new TrafficTestMotionStats();
            interaction = new TrafficInteractionStats();
            peakVehicles = 0; minimumObservedSpeed = float.PositiveInfinity; maximumObservedSpeed = 0f;
        }

        private void FixedUpdate()
        {
            if (Running && (UnityEngine.Object)behavior.Model != activeModel)
            { StopRun(); status = "Model changed - start a new test"; return; }
            ObserveVehicles();
        }

        private void ObserveVehicles()
        {
            if (!Running || trial.State != TrialState.Running) return;
            peakVehicles = Mathf.Max(peakVehicles, scenario.Vehicles.Count);
            foreach (var vehicle in scenario.Vehicles)
            {
                if (vehicle.Vehicle == null) continue;
                minimumObservedSpeed = Mathf.Min(minimumObservedSpeed, vehicle.Vehicle.SpeedMps);
                maximumObservedSpeed = Mathf.Max(maximumObservedSpeed, vehicle.Vehicle.SpeedMps);
            }
        }

        private void Decision(PedestrianDecisionSample sample)
        {
            if (!Running || motion == null || trial.State != TrialState.Running) return;
            ObserveVehicles();
            motion.Record(trial.ElapsedSeconds, sample.DesiredVelocity, sample.ActualVelocity,
                sample.IsMovingBackward, player.WalkSpeed);
            interaction.Record(trial.ElapsedSeconds, player.transform.position, sample.DesiredVelocity, scenario);
        }

        private void Finished(TrialOutcome outcome, float episodeReward)
        {
            if (!Running || motion == null || outcome == TrialOutcome.None) return;
            motion.Finish(trial.ElapsedSeconds);
            interaction.Finish(trial.ElapsedSeconds);
            episodeUnfinished = false;
            Report.completed++;
            if (outcome == TrialOutcome.Success) Report.success++;
            if (outcome == TrialOutcome.Collision) Report.collision++;
            if (outcome == TrialOutcome.Timeout) Report.timeout++;
            if (outcome == TrialOutcome.Fall) Report.fall++;
            if (outcome == TrialOutcome.OutOfBounds) Report.out_of_bounds++;
            if (motion.longest_requested_wait_seconds >= .25f) Report.episodes_with_requested_stop++;
            Report.episodes.Add(new TrafficTestEpisode {
                index = Report.completed, trial_id = trial.CurrentContext.trialId,
                seed = trial.CurrentContext.scenario.randomSeed, profile = CurrentProfile.name,
                outcome = outcome.ToString(), termination_reason = trial.CompletionReason,
                collision_observed = trial.CollisionObserved, fall_observed = trial.FallObserved,
                out_of_bounds_observed = trial.OutOfBoundsObserved,
                elapsed_seconds = trial.ElapsedSeconds, reward = episodeReward,
                peak_vehicles = Mathf.Max(peakVehicles, scenario.Vehicles.Count), vehicles_spawned = scenario.VehicleSpawnCount,
                minimum_observed_vehicle_kmh = float.IsPositiveInfinity(minimumObservedSpeed) ? 0f : minimumObservedSpeed * 3.6f,
                maximum_observed_vehicle_kmh = maximumObservedSpeed * 3.6f, motion = motion, interaction = interaction });
            bool targetReached = Report.restart_failed_trials ? Report.success >= Report.target : Report.completed >= Report.target;
            if (targetReached)
            {
                Running = false; status = "Completed"; Report.status = "Completed";
                Freeze(); SessionEnded?.Invoke(); Time.timeScale = savedTimeScale;
            }
            else if (Report.restart_failed_trials && outcome != TrialOutcome.Success)
            {
                // Leave the Agent alive: it consumes this terminal reward and
                // resets via its ordinary EndEpisode -> TrialManager lifecycle.
                status = "Retrying after " + outcome;
            }
            Save();
        }

        private void Freeze()
        {
            if (agent != null) agent.enabled = false;
            if (player != null) player.enabled = false;
            if (trial != null) trial.enabled = false;
            if (scenario != null) scenario.StopVehicleStream();
        }

        private void Save()
        {
            if (Report == null || string.IsNullOrEmpty(OutputPath)) return;
            File.WriteAllText(OutputPath, JsonUtility.ToJson(Report, true));
        }

        private void Resolve()
        {
            if (scenario == null) scenario = FindAnyObjectByType<ScenarioManager>();
            if (trial == null) trial = FindAnyObjectByType<TrialManager>();
            if (agent == null) agent = FindAnyObjectByType<PedestrianAgent>();
            if (player == null && agent != null) player = agent.GetComponent<PlayerController>();
            if (reward == null && agent != null)
                foreach (var candidate in FindObjectsByType<CrossingRewardBase>(FindObjectsSortMode.None))
                    if (candidate.enabled && candidate.gameObject.scene == gameObject.scene) { reward = candidate; break; }
        }

        private void OnDisable()
        {
            StopRun();
            if (!subscribed) return;
            if (trial != null) trial.TrialPreparing -= PrepareTrial;
            if (reward != null) reward.EpisodeFinished -= Finished;
            if (agent != null) agent.DecisionSampled -= Decision;
            subscribed = false;
        }

        private void OnDestroy()
        {
            if (scenario != null && originalConfig != null) scenario.RestoreScenarioAfterEvaluation(originalConfig);
            if (runtimeConfig != null) Destroy(runtimeConfig);
        }

        private void OnGUI()
        {
            float width = Mathf.Min(330f, Screen.width - 20f);
            GUILayout.BeginArea(new Rect(Mathf.Max(10f, Screen.width - width - 12f), 18f, width,
                (HumanDriverMode ? 430f : 340f) + (trial != null && (trial.TimeoutDisabled || restartFailedTrials) ? 50f : 0f)), GUI.skin.box);
            GUILayout.Label(HumanDriverMode ? "HUMAN DRIVER / POLICY AGENT" : interactionSuite ? "VEHICLE INTERACTION TEST v1" : "MULTI-TRAFFIC MODEL TEST");
            GUILayout.Label(status);
            if (trial != null && trial.SuccessOnlyCompletion)
                GUILayout.Label("OBSERVATION ONLY: no timeout / failure termination.\nOnly reaching the goal ends the trial; R resets.");
            else if (trial != null && trial.TimeoutDisabled)
                GUILayout.Label(restartFailedTrials ? "NO TIMEOUT | Auto retry on collision / boundary / fall.\nSession stops after a successful crossing."
                    : "NO TIMEOUT | Normal collision / boundary / fall termination.");
            GUILayout.Label("Model: " + (behavior != null && behavior.Model != null ? behavior.Model.name : "NONE"));
            if (CurrentProfile != null && HumanDriverMode)
                GUILayout.Label("Initial " + CurrentProfile.minimumKmh + "-" + CurrentProfile.maximumKmh +
                    " km/h | spawn " + CurrentProfile.minimumSpawnMeters + "-" + CurrentProfile.maximumSpawnMeters + " m");
            else if (CurrentProfile != null)
                GUILayout.Label(CurrentProfile.name + " | " + CurrentProfile.minimumKmh + "-" + CurrentProfile.maximumKmh + " km/h\n" +
                    (CurrentProfile.initialFrontArrivalSeconds > 0f ? "First front ETA " + CurrentProfile.initialFrontArrivalSeconds + " s"
                    : "Spawn " + CurrentProfile.minimumSpawnMeters + "-" + CurrentProfile.maximumSpawnMeters + " m") + " | every " + CurrentProfile.intervalSeconds + " s");
            GUILayout.Label("Traffic: " + (scenario != null ? scenario.Vehicles.Count : 0) + " | peak " + peakVehicles);
            if (Report != null)
                GUILayout.Label((Report.restart_failed_trials ? "Attempts " + Report.completed + " | Success target " + Report.target
                    : "Trials " + Report.completed + "/" + Report.target) + " | Success " + Report.success +
                    " | Collision " + Report.collision + " | Timeout " + Report.timeout +
                    "\nFall " + Report.fall + " | Out of bounds " + Report.out_of_bounds +
                    "\nEpisodes with stop >=0.25s: " + Report.episodes_with_requested_stop);
            if (motion != null) GUILayout.Label("Longest requested stop: " + motion.longest_requested_wait_seconds.ToString("0.00") + " s");
            if (HumanDriverMode) GetComponent<HumanVehicleTestDriver>()?.DrawHud();
            GUI.enabled = !Running;
            if (GUILayout.Button(humanDrivesVehicle && restartFailedTrials ? "Start until " + episodes + " successful crossing(s)"
                : "Start new " + episodes + "-trial test")) StartRun();
            GUI.enabled = Running;
            if (GUILayout.Button("Stop and save")) StopRun();
            GUI.enabled = true;
            GUILayout.EndArea();
        }
    }

    [Serializable] public sealed class TrafficTestEpisode
    {
        public int index, seed, peak_vehicles, vehicles_spawned;
        public string trial_id, profile, outcome, termination_reason;
        public bool collision_observed, fall_observed, out_of_bounds_observed;
        public float elapsed_seconds, reward, minimum_observed_vehicle_kmh, maximum_observed_vehicle_kmh;
        public TrafficTestMotionStats motion;
        public TrafficInteractionStats interaction;
    }

    [Serializable] public sealed class TrafficTestReport
    {
        public string model_asset, model_run_label, scene, status, routes, reward_type, model_sha256;
        public int interaction_suite_version, environment_safety_version;
        public int[] case_seeds;
        public float maximum_frame_delta;
        public int target, base_seed, completed, success, collision, timeout, fall, out_of_bounds, episodes_with_requested_stop, aborted_trials;
        public bool deterministic, force_non_reactive, human_drives_vehicle, success_only_completion, manual_steering_enabled;
        public bool timeout_disabled, restart_failed_trials;
        public float observation_speed_scale_mps, timeout_seconds, human_driver_maximum_kmh;
        public TrafficTestProfile[] profiles;
        public string measurement_notes = "Stop threshold 0.05m/s; sustained stops exclude first 0.25s; actual stillness alone is not voluntary waiting. Spawn interval is an attempt, not a guarantee; following guards can slow cars. Only focus vehicle is represented by the existing 25 observations. Sampling normalization remains at source scene maximum speed; out-of-range values still clip.";
        public List<TrafficTestEpisode> episodes = new List<TrafficTestEpisode>();
    }
}
