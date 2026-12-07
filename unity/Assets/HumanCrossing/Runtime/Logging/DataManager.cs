using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Training;
using HumanCrossing.Trials;
using HumanCrossing.Utils;
using HumanCrossing.Vehicle;
using UnityEngine;

namespace HumanCrossing.Logging
{
    public sealed class DataManager : MonoBehaviour
    {
        private const float SamplingIntervalSeconds = 0.05f;

        [SerializeField] private string subjectId = "S_TEST";
        [SerializeField] private Camera headCamera;
        [Tooltip("Optional new dataset folder; empty preserves the existing raw-data path.")]
        [SerializeField] private string collectionSet = "";

        private readonly List<TrialEventRecord> events =
            new List<TrialEventRecord>();
        private readonly List<VehicleScenarioMetadata> vehicleScenarios =
            new List<VehicleScenarioMetadata>();

        private PlayerController player;
        private ScenarioManager scenarioManager;
        [SerializeField] private PedestrianAgent pedestrianAgent;
        private TrialContext context;
        private StreamWriter pedestrianWriter;
        private StreamWriter vehicleWriter;
        private StreamWriter headPoseWriter;
        private StreamWriter handPoseWriter;
        private PicoControllerTeleop handControls;
        private StreamWriter controllerWriter;
        private StreamWriter trainingSamplesWriter;
        private StreamWriter predictedHandsWriter;
        private PredictedHandPose predictedHands;
        private float trialStartTime;
        private float nextSampleTime;
        private string currentTrialDirectory;
        private int decisionSampleIndex;
        private bool agentSubscribed;
        private int trainingObservationSize = PedestrianObservationBuilder.ObservationSize;

        public bool IsRecording { get; private set; }
        public string CurrentTrialDirectory { get { return currentTrialDirectory; } }
        public string DataRoot { get; private set; }
        public string CollectionMode { get; private set; }
        public string CollectionSet => collectionSet;
        public event Action TrialLogStarted;

        private void Awake()
        {
            DataRoot = CollectionSetPath.Append(ResolveDataRoot(), collectionSet);
            CollectionMode = ResolveCollectionMode();
        }

        private void OnEnable()
        {
            if (pedestrianAgent == null)
            {
                pedestrianAgent = FindAnyObjectByType<PedestrianAgent>();
            }

            SubscribeToAgent();
        }

        private void OnDisable()
        {
            UnsubscribeFromAgent();
        }

        private void Update()
        {
            if (!IsRecording || Time.time < nextSampleTime)
            {
                return;
            }

            WriteSample(Time.time - trialStartTime);
            nextSampleTime += SamplingIntervalSeconds;

            if (nextSampleTime < Time.time - SamplingIntervalSeconds)
            {
                nextSampleTime = Time.time + SamplingIntervalSeconds;
            }
        }

        private void OnDestroy()
        {
            UnsubscribeFromAgent();
            CloseWriters();
        }

        public void BeginTrial(
            TrialContext trialContext,
            PlayerController trialPlayer,
            ScenarioManager trialScenarioManager)
        {
            if (trialContext == null)
            {
                throw new ArgumentNullException(nameof(trialContext));
            }

            CloseWriters();
            events.Clear();
            vehicleScenarios.Clear();

            context = trialContext;
            player = trialPlayer;
            handControls = player != null ? player.GetComponent<PicoControllerTeleop>() : null;
            scenarioManager = trialScenarioManager;
            trainingObservationSize = pedestrianAgent != null
                ? pedestrianAgent.InputObservationSize : PedestrianObservationBuilder.ObservationSize;
            trialStartTime = Time.time;
            nextSampleTime = Time.time;
            decisionSampleIndex = 0;

            currentTrialDirectory = CreateUniqueTrialDirectory(trialContext);
            Directory.CreateDirectory(currentTrialDirectory);

            pedestrianWriter = CreateWriter(
                "pedestrian.csv",
                "timestamp,position_x,position_y,position_z,velocity_x,velocity_y,velocity_z,speed,is_running");
            vehicleWriter = CreateWriter(
                "vehicles.csv",
                "timestamp,vehicle_id,position_x,position_y,position_z,velocity_x,velocity_y,velocity_z,speed_mps,distance_to_pedestrian,ttc,vehicle_type,width_m,height_m,length_m,initial_speed_mps,target_speed_mps,acceleration_mps2,response_profile,motion_state,is_braking,conflict_predicted,required_deceleration_mps2" +
                (trainingObservationSize == PedestrianObservationBuilderV2.ObservationSize || PedestrianObservationBuilderV7.IsMultiVehicleSize(trainingObservationSize)
                    ? ",steering_angle_degrees,heading_x,heading_z" : ""));
            headPoseWriter = CreateWriter(
                "head_pose.csv",
                "timestamp,position_x,position_y,position_z,rotation_x,rotation_y,rotation_z,rotation_w,source");
            handPoseWriter = CreateWriter("hand_pose.csv",
                "timestamp,hand,is_tracked,position_x,position_y,position_z,rotation_x,rotation_y,rotation_z,rotation_w,local_position_x,local_position_y,local_position_z,local_rotation_x,local_rotation_y,local_rotation_z,local_rotation_w,source");
            controllerWriter = CreateWriter(
                "controller.csv",
                "timestamp,action_velocity_x,action_velocity_z,desired_velocity_x_mps,desired_velocity_z_mps,actual_velocity_x,actual_velocity_y,actual_velocity_z,is_moving_backward,facing_x,facing_z");
            trainingSamplesWriter = CreateWriter(
                "training_samples.csv",
                BuildTrainingSampleHeader());
            predictedHands = pedestrianAgent != null && pedestrianAgent.PredictsHands
                ? pedestrianAgent.GetComponent<PredictedHandPose>() : null;
            if (predictedHands != null)
                predictedHandsWriter = CreateWriter("predicted_hand_pose.csv",
                    "timestamp,sample_index,is_valid,left_local_x_m,left_local_y_m,left_local_z_m,right_local_x_m,right_local_y_m,right_local_z_m");

            IsRecording = true;
            RecordEvent("trial_started");
            RecordVehicleScenario(
                scenarioManager.ActiveSample,
                scenarioManager.ActiveVehicleIndex);
            RecordEvent("vehicle_spawned");
            TrialLogStarted?.Invoke();
        }

        public void RecordVehicleScenario(ScenarioSample sample, int vehicleIndex)
        {
            if (!IsRecording || vehicleIndex < 1)
            {
                return;
            }

            string vehicleId = "vehicle_" + vehicleIndex.ToString("D2");
            VehicleController loggedVehicle = scenarioManager.GetVehicle(vehicleIndex)?.Vehicle;
            for (int i = 0; i < vehicleScenarios.Count; i++)
            {
                if (vehicleScenarios[i].vehicle_id == vehicleId)
                {
                    return;
                }
            }

            vehicleScenarios.Add(new VehicleScenarioMetadata
            {
                response_profile = sample.vehicleResponseProfile.ToLogValue(),
                vehicle_id = vehicleId,
                vehicle_index = vehicleIndex,
                random_seed = sample.randomSeed,
                vehicle_type = sample.vehicleArchetype.ToLogValue(),
                speed_mps = sample.vehicleSpeedMps,
                spawn_distance = sample.spawnDistance,
                entry_route = loggedVehicle != null && loggedVehicle.Route != null
                    ? loggedVehicle.Route.Entry.ToString() : "Straight",
                route_distance_to_crossing = loggedVehicle != null && loggedVehicle.Route != null
                    ? loggedVehicle.Route.DistanceToCrossing : sample.spawnDistance,
                estimated_arrival_seconds = sample.estimatedArrivalSeconds,
                width_m = sample.vehicleDimensions.width,
                height_m = sample.vehicleDimensions.height,
                length_m = sample.vehicleDimensions.length,
                comfortable_deceleration_mps2 =
                    VehicleResponseCatalog.GetDynamics(sample.vehicleArchetype)
                        .comfortableDecelerationMps2,
                emergency_deceleration_mps2 =
                    VehicleResponseCatalog.GetDynamics(sample.vehicleArchetype)
                        .emergencyDecelerationMps2,
                acceleration_mps2 =
                    VehicleResponseCatalog.GetDynamics(sample.vehicleArchetype)
                        .accelerationMps2
            });
        }

        public void RecordEvent(string eventName)
        {
            if (!IsRecording || string.IsNullOrWhiteSpace(eventName))
            {
                return;
            }

            events.Add(new TrialEventRecord
            {
                timestamp = Mathf.Max(0f, Time.time - trialStartTime),
                event_name = eventName
            });
        }

        public void EndTrial(TrialOutcome outcome, float durationSeconds, string terminationReason = null)
        {
            if (!IsRecording)
            {
                return;
            }

            WriteSample(Mathf.Max(0f, Time.time - trialStartTime));
            RecordEvent("trial_ended");

            FlushWriters();
            WriteEvents();
            WriteMetadata(outcome, durationSeconds, terminationReason);

            IsRecording = false;
            CloseWriters();
        }

        public void Configure(
            string newSubjectId,
            Camera newHeadCamera,
            PedestrianAgent newPedestrianAgent = null)
        {
            subjectId = string.IsNullOrWhiteSpace(newSubjectId)
                ? "S_TEST"
                : newSubjectId;
            headCamera = newHeadCamera;
            UnsubscribeFromAgent();
            pedestrianAgent = newPedestrianAgent;
            SubscribeToAgent();
        }

        private void SubscribeToAgent()
        {
            if (pedestrianAgent != null && !agentSubscribed)
            {
                pedestrianAgent.DecisionSampled += HandleDecisionSampled;
                agentSubscribed = true;
            }
        }

        private void UnsubscribeFromAgent()
        {
            if (pedestrianAgent != null && agentSubscribed)
            {
                pedestrianAgent.DecisionSampled -= HandleDecisionSampled;
            }

            agentSubscribed = false;
        }

        private void WriteSample(float timestamp)
        {
            if (player == null)
            {
                return;
            }

            Vector3 playerPosition = player.transform.position;
            Vector3 playerVelocity = player.CurrentVelocity;
            pedestrianWriter.WriteLine(string.Join(
                ",",
                F(timestamp),
                F(playerPosition.x),
                F(playerPosition.y),
                F(playerPosition.z),
                F(playerVelocity.x),
                F(playerVelocity.y),
                F(playerVelocity.z),
                F(playerVelocity.magnitude),
                B(player.IsRunning)));

            WriteVehicleSample(timestamp, playerPosition, playerVelocity);
            WriteHeadPoseSample(timestamp);
            WriteHandPoseSample(timestamp);

            controllerWriter.WriteLine(string.Join(
                ",",
                F(timestamp),
                F(player.CurrentVelocityCommand.x),
                F(player.CurrentVelocityCommand.y),
                F(player.DesiredPlanarVelocity.x),
                F(player.DesiredPlanarVelocity.z),
                F(playerVelocity.x),
                F(playerVelocity.y),
                F(playerVelocity.z),
                B(player.IsMovingBackward),
                F(player.FacingDirection.x),
                F(player.FacingDirection.z)));
        }

        private void HandleDecisionSampled(PedestrianDecisionSample sample)
        {
            if (!IsRecording || trainingSamplesWriter == null || sample == null)
            {
                return;
            }

            List<string> fields = new List<string>(45)
            {
                F(Mathf.Max(0f, Time.time - trialStartTime)),
                decisionSampleIndex.ToString(CultureInfo.InvariantCulture)
            };
            decisionSampleIndex++;

            float[] observations = sample.Observations;
            if (observations == null || observations.Length != trainingObservationSize)
                throw new InvalidOperationException("Decision sample observation schema differs from this trial.");
            for (int i = 0; i < trainingObservationSize; i++)
            {
                fields.Add(F(observations[i]));
            }

            fields.Add(F(sample.Position.x));
            fields.Add(F(sample.Position.y));
            fields.Add(F(sample.Position.z));
            fields.Add(F(sample.ActualVelocity.x));
            fields.Add(F(sample.ActualVelocity.y));
            fields.Add(F(sample.ActualVelocity.z));
            fields.Add(F(sample.VelocityAction.x));
            fields.Add(F(sample.VelocityAction.y));
            fields.Add(F(sample.DesiredVelocity.x));
            fields.Add(F(sample.DesiredVelocity.z));
            fields.Add(F(sample.FacingDirection.x));
            fields.Add(F(sample.FacingDirection.z));
            fields.Add(B(sample.IsMovingBackward));
            if(pedestrianAgent!=null&&pedestrianAgent.RecordsTrackedHandActions)
            {
                Vector3 left=pedestrianAgent.LastLeftHandActionLocal,right=pedestrianAgent.LastRightHandActionLocal;
                fields.AddRange(new[]{F(left.x),F(left.y),F(left.z),F(right.x),F(right.y),F(right.z),B(pedestrianAgent.LastHandTargetsTracked)});
            }
            trainingSamplesWriter.WriteLine(string.Join(",", fields));
            if (predictedHandsWriter != null && predictedHands != null)
            {
                Vector3 left = predictedHands.LeftLocal, right = predictedHands.RightLocal;
                predictedHandsWriter.WriteLine(string.Join(",", fields[0], fields[1], B(predictedHands.HasPrediction),
                    F(left.x), F(left.y), F(left.z), F(right.x), F(right.y), F(right.z)));
            }
        }

        private string BuildTrainingSampleHeader()
        {
            List<string> fields = new List<string>
            {
                "timestamp",
                "sample_index"
            };
            for (int i = 0; i < trainingObservationSize; i++)
            {
                fields.Add("obs_" + i.ToString("D2", CultureInfo.InvariantCulture));
            }

            fields.AddRange(new[]
            {
                "position_x",
                "position_y",
                "position_z",
                "actual_velocity_x",
                "actual_velocity_y",
                "actual_velocity_z",
                "action_velocity_x",
                "action_velocity_z",
                "desired_velocity_x_mps",
                "desired_velocity_z_mps",
                "facing_x",
                "facing_z",
                "is_moving_backward"
            });
            if(pedestrianAgent!=null&&pedestrianAgent.RecordsTrackedHandActions)
                fields.AddRange(new[]{"action_left_hand_local_x_m","action_left_hand_local_y_m","action_left_hand_local_z_m",
                    "action_right_hand_local_x_m","action_right_hand_local_y_m","action_right_hand_local_z_m","hand_targets_tracked"});
            return string.Join(",", fields);
        }

        private void WriteVehicleSample(
            float timestamp,
            Vector3 playerPosition,
            Vector3 playerVelocity)
        {
            if (scenarioManager == null) return;
            foreach (var item in scenarioManager.Vehicles)
                if (item.Vehicle != null) WriteOneVehicleSample(item.Vehicle, item.Index, timestamp, playerPosition, playerVelocity);
        }

        private void WriteOneVehicleSample(VehicleController vehicle, int vehicleIndex, float timestamp,
            Vector3 playerPosition, Vector3 playerVelocity)
        {
            if (vehicle == null)
            {
                return;
            }

            Vector3 vehiclePosition = vehicle.transform.position;
            Vector3 vehicleVelocity = vehicle.Velocity;
            Vector3 relativePosition = vehiclePosition - playerPosition;
            Vector3 relativeVelocity = vehicleVelocity - playerVelocity;
            float ttc = vehicle.Route != null ? vehicle.CalculateTtc(playerPosition, playerVelocity)
                : TtcUtility.Calculate(relativePosition, relativeVelocity);
            if (PedestrianObservationBuilderV7.IsMultiVehicleSize(trainingObservationSize))
            {
                Vector3 h = vehicle.transform.rotation * Vector3.back;
                var controller = player != null ? player.GetComponent<CharacterController>() : null;
                float radius = controller != null ? controller.radius*Mathf.Max(Mathf.Abs(player.transform.lossyScale.x),Mathf.Abs(player.transform.lossyScale.z)) : .34f;
                ttc = PlanarFootprintTtc.Calculate(new Vector2(relativePosition.x,relativePosition.z),
                    new Vector2(relativeVelocity.x,relativeVelocity.z),new Vector2(h.x,h.z),
                    vehicle.Dimensions.width,vehicle.Dimensions.length,radius,PedestrianObservationBuilderV7.TtcHorizon);
            }

            string vehicleRow = string.Join(
                ",",
                F(timestamp),
                "vehicle_" + vehicleIndex.ToString("D2"),
                F(vehiclePosition.x),
                F(vehiclePosition.y),
                F(vehiclePosition.z),
                F(vehicleVelocity.x),
                F(vehicleVelocity.y),
                F(vehicleVelocity.z),
                F(vehicle.SpeedMps),
                F(relativePosition.magnitude),
                float.IsInfinity(ttc) ? string.Empty : F(ttc),
                vehicle.Archetype.ToLogValue(),
                F(vehicle.Dimensions.width),
                F(vehicle.Dimensions.height),
                F(vehicle.Dimensions.length),
                F(vehicle.InitialSpeedMps),
                F(vehicle.TargetSpeedMps),
                F(vehicle.CurrentAccelerationMps2),
                vehicle.ResponseProfile.ToLogValue(),
                vehicle.MotionState.ToLogValue(),
                B(vehicle.IsBraking),
                B(vehicle.ConflictPredicted),
                float.IsInfinity(
                    vehicle.ConflictAssessment.requiredDecelerationMps2)
                    ? string.Empty
                    : F(vehicle.ConflictAssessment.requiredDecelerationMps2));
            if (trainingObservationSize == PedestrianObservationBuilderV2.ObservationSize || PedestrianObservationBuilderV7.IsMultiVehicleSize(trainingObservationSize))
            {
                Vector3 heading = vehicle.transform.rotation * Vector3.back;
                vehicleRow += "," + string.Join(",", F(vehicle.SteeringAngle), F(heading.x), F(heading.z));
            }
            vehicleWriter.WriteLine(vehicleRow);
        }

        private void WriteHandPoseSample(float timestamp)
        {
            if (handControls == null) handControls = player.GetComponent<PicoControllerTeleop>();
            bool available = handControls != null && handControls.isActiveAndEnabled;
            if (available) handControls.RefreshHandsForLogging();
            string source = !available ? "unavailable" : handControls.RemoteHandSource ? "lan_replica" : "xr_controller";
            WriteOneHand(timestamp, "left", available && handControls.LeftTracked,
                available ? handControls.LeftPosition : Vector3.zero,
                available ? handControls.LeftRotation : Quaternion.identity, source);
            WriteOneHand(timestamp, "right", available && handControls.RightTracked,
                available ? handControls.RightPosition : Vector3.zero,
                available ? handControls.RightRotation : Quaternion.identity, source);
        }

        private void WriteOneHand(float timestamp, string side, bool tracked, Vector3 position, Quaternion rotation, string source)
        {
            tracked &= PicoTrackingMath.Finite(position) && PicoTrackingMath.ValidRotation(rotation);
            var fields = new List<string> { F(timestamp), side, B(tracked) };
            if (tracked)
            {
                rotation = rotation.normalized;
                Vector3 localPosition = player.transform.InverseTransformPoint(position);
                Quaternion localRotation = (Quaternion.Inverse(player.transform.rotation) * rotation).normalized;
                fields.AddRange(new[] { F(position.x), F(position.y), F(position.z),
                    F(rotation.x), F(rotation.y), F(rotation.z), F(rotation.w),
                    F(localPosition.x), F(localPosition.y), F(localPosition.z),
                    F(localRotation.x), F(localRotation.y), F(localRotation.z), F(localRotation.w) });
            }
            else for (int i=0; i<14; i++) fields.Add(string.Empty);
            fields.Add(source);
            handPoseWriter.WriteLine(string.Join(",", fields));
        }

        private void WriteHeadPoseSample(float timestamp)
        {
            Transform pose = headCamera != null
                ? headCamera.transform
                : player.transform;
            Vector3 position = pose.position;
            Quaternion rotation = pose.rotation;

            headPoseWriter.WriteLine(string.Join(
                ",",
                F(timestamp),
                F(position.x),
                F(position.y),
                F(position.z),
                F(rotation.x),
                F(rotation.y),
                F(rotation.z),
                F(rotation.w),
                "head_direction"));
        }

        private void WriteMetadata(TrialOutcome outcome, float durationSeconds, string terminationReason)
        {
            TrialMetadata metadata = new TrialMetadata
            {
                subject_id = context.subjectId,
                collection_mode = CollectionMode,
                trial_id = context.trialId,
                scenario_id = context.scenario.scenarioId,
                start_time_utc = context.startedAtUtc,
                duration_seconds = durationSeconds,
                outcome = outcome.ToLogValue(),
                termination_reason = terminationReason ?? outcome.ToLogValue(),
                collision = outcome == TrialOutcome.Collision,
                timeout = outcome == TrialOutcome.Timeout,
                fall = outcome == TrialOutcome.Fall,
                out_of_bounds = outcome == TrialOutcome.OutOfBounds,
                random_seed = context.scenario.randomSeed,
                vehicle_type =
                    context.scenario.vehicleArchetype.ToLogValue(),
                vehicle_response_profile =
                    context.scenario.vehicleResponseProfile.ToLogValue(),
                vehicle_speed_mps = context.scenario.vehicleSpeedMps,
                vehicle_speed_kmh = context.scenario.vehicleSpeedMps * 3.6f,
                vehicle_spawn_distance = context.scenario.spawnDistance,
                estimated_arrival_seconds =
                    context.scenario.estimatedArrivalSeconds,
                vehicles_spawned = scenarioManager != null
                    ? scenarioManager.VehicleSpawnCount
                    : 0,
                vehicles = vehicleScenarios.ToArray(),
                sampling_rate_hz = 20f,
                collection_set = collectionSet,
                hand_pose_schema_version = 1,
                hand_pose_file = "hand_pose.csv",
                hand_pose_semantics = "controller_target_world_and_player_local_meters_quaternion_xyzw",
                observation_size = trainingObservationSize,
                observation_schema = pedestrianAgent != null ? pedestrianAgent.ObservationSchemaId : "legacy25_v1",
                observation_speed_scale_mps = scenarioManager != null ? scenarioManager.ObservationMaximumSpeedMps : 0f
            };
            var trial = FindAnyObjectByType<TrialManager>();
            metadata.success_only_completion = trial != null && trial.SuccessOnlyCompletion;
            metadata.timeout_disabled = trial != null && trial.TimeoutDisabled;
            metadata.collision_observed = trial != null && trial.CollisionObserved;
            metadata.fall_observed = trial != null && trial.FallObserved;
            metadata.out_of_bounds_observed = trial != null && trial.OutOfBoundsObserved;

            string path = Path.Combine(currentTrialDirectory, "metadata.json");
            File.WriteAllText(path, JsonUtility.ToJson(metadata, true));
        }

        private void WriteEvents()
        {
            string path = Path.Combine(currentTrialDirectory, "events.json");
            using (StreamWriter writer = new StreamWriter(path, false))
            {
                writer.WriteLine("[");
                for (int i = 0; i < events.Count; i++)
                {
                    string json = JsonUtility.ToJson(events[i], true);
                    string[] lines = json.Replace("\r", string.Empty).Split('\n');
                    for (int lineIndex = 0; lineIndex < lines.Length; lineIndex++)
                    {
                        writer.Write("  ");
                        writer.Write(lines[lineIndex]);
                        if (lineIndex == lines.Length - 1 && i < events.Count - 1)
                        {
                            writer.Write(",");
                        }

                        writer.WriteLine();
                    }
                }

                writer.WriteLine("]");
            }
        }

        private StreamWriter CreateWriter(string fileName, string header)
        {
            StreamWriter writer = new StreamWriter(
                Path.Combine(currentTrialDirectory, fileName),
                false);
            writer.WriteLine(header);
            writer.AutoFlush = true;
            return writer;
        }

        private string CreateUniqueTrialDirectory(TrialContext trialContext)
        {
            string subjectDirectory = Path.Combine(
                DataRoot,
                "subject_" + SanitizePathPart(trialContext.subjectId));
            string baseDirectory = Path.Combine(
                subjectDirectory,
                "trial_" + SanitizePathPart(trialContext.trialId));

            if (!Directory.Exists(baseDirectory))
            {
                return baseDirectory;
            }

            return baseDirectory + "_" +
                   DateTime.UtcNow.ToString(
                       "yyyyMMdd_HHmmss_fff",
                       CultureInfo.InvariantCulture);
        }

        private static string ResolveDataRoot()
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                const string prefix = "--dataRoot=";
                if (!arguments[i].StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string candidate = arguments[i].Substring(prefix.Length).Trim('"');
                if (Path.IsPathRooted(candidate))
                {
                    return Path.GetFullPath(candidate);
                }

                string projectRoot = Path.GetFullPath(
                    Path.Combine(Application.dataPath, ".."));
                return Path.GetFullPath(Path.Combine(projectRoot, candidate));
            }

            return Path.Combine(
                Application.persistentDataPath,
                "HumanCrossingIL",
                "data",
                "raw");
        }

        private static string ResolveCollectionMode()
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                const string prefix = "--collectionMode=";
                if (arguments[i].StartsWith(
                    prefix,
                    StringComparison.OrdinalIgnoreCase))
                {
                    string value = arguments[i].Substring(prefix.Length).Trim('"');
                    return string.IsNullOrWhiteSpace(value)
                        ? "manual"
                        : value;
                }
            }

            for (int i = 0; i < arguments.Length; i++)
            {
                if (arguments[i].StartsWith(
                    "--collectExpertTrials=",
                    StringComparison.OrdinalIgnoreCase))
                {
                    return "scripted_expert";
                }
            }

            return "manual";
        }

        private void FlushWriters()
        {
            if (pedestrianWriter != null) pedestrianWriter.Flush();
            if (vehicleWriter != null) vehicleWriter.Flush();
            if (headPoseWriter != null) headPoseWriter.Flush();
            if (handPoseWriter != null) handPoseWriter.Flush();
            if (controllerWriter != null) controllerWriter.Flush();
            if (trainingSamplesWriter != null) trainingSamplesWriter.Flush();
        }

        private void CloseWriters()
        {
            CloseWriter(ref pedestrianWriter);
            CloseWriter(ref vehicleWriter);
            CloseWriter(ref headPoseWriter);
            CloseWriter(ref handPoseWriter);
            CloseWriter(ref controllerWriter);
            CloseWriter(ref trainingSamplesWriter);
            CloseWriter(ref predictedHandsWriter);
        }

        private static void CloseWriter(ref StreamWriter writer)
        {
            if (writer == null)
            {
                return;
            }

            writer.Dispose();
            writer = null;
        }

        private static string F(float value)
        {
            return value.ToString("0.######", CultureInfo.InvariantCulture);
        }

        private static string B(bool value)
        {
            return value ? "true" : "false";
        }

        private static string SanitizePathPart(string value)
        {
            char[] invalidCharacters = Path.GetInvalidFileNameChars();
            string result = value;
            for (int i = 0; i < invalidCharacters.Length; i++)
            {
                result = result.Replace(invalidCharacters[i], '_');
            }

            return result;
        }

        [Serializable]
        private sealed class TrialEventRecord
        {
            public float timestamp;
            public string event_name;
        }

        [Serializable]
        private sealed class TrialMetadata
        {
            public string subject_id;
            public string collection_mode;
            public string trial_id;
            public string scenario_id;
            public string start_time_utc;
            public float duration_seconds;
            public string outcome;
            public string termination_reason;
            public bool collision;
            public bool timeout;
            public bool fall;
            public bool out_of_bounds;
            public int random_seed;
            public string vehicle_type;
            public string vehicle_response_profile;
            public float vehicle_speed_mps;
            public float vehicle_speed_kmh;
            public float vehicle_spawn_distance;
            public float estimated_arrival_seconds;
            public int vehicles_spawned;
            public VehicleScenarioMetadata[] vehicles;
            public float sampling_rate_hz;
            public bool success_only_completion, collision_observed, fall_observed, out_of_bounds_observed;
            public bool timeout_disabled;
            public string collection_set;
            public int hand_pose_schema_version;
            public string hand_pose_file;
            public string hand_pose_semantics;
            public float observation_speed_scale_mps;
            public int observation_size;
            public string observation_schema;
        }

        [Serializable]
        private sealed class VehicleScenarioMetadata
        {
            public string response_profile;
            public string vehicle_id;
            public int vehicle_index;
            public int random_seed;
            public string vehicle_type;
            public float speed_mps;
            public float spawn_distance;
            public string entry_route;
            public float route_distance_to_crossing;
            public float estimated_arrival_seconds;
            public float width_m;
            public float height_m;
            public float length_m;
            public float comfortable_deceleration_mps2;
            public float emergency_deceleration_mps2;
            public float acceleration_mps2;
        }
    }
}
