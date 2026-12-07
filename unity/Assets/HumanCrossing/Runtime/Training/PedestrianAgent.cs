using System;
using HumanCrossing.Events;
using HumanCrossing.Input;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace HumanCrossing.Training
{
    [RequireComponent(typeof(PlayerController))]
    [RequireComponent(typeof(BehaviorParameters))]
    public sealed class PedestrianAgent : Agent
    {
        public const string BehaviorName = "PedestrianContinuous";
        public const int ObservationSize =
            PedestrianObservationBuilder.ObservationSize;
        public const int ContinuousActionCount = 2;

        [Header("Scene references")]
        [SerializeField] private PlayerController player;
        [SerializeField] private TrialManager trialManager;
        [SerializeField] private ScenarioManager scenarioManager;
        [SerializeField] private CrossingRewardBase crossingReward;
        [SerializeField] private Transform goalTransform;
        [Tooltip("1 = Legacy25; 2 = VehicleHands35; 3 = VehicleHands32; 4 = SafetyHandsV5; 5 = MotionHistoryV6; 6 = MultiVehicleV7 (125); 7 = Facing127; 8 = Forecast Risk115; 9 = Maneuver133; 10 = Risk116 Alpha.")]
        [SerializeField] private int observationSchemaVersion = 1;
        [Range(0f, 1f), Tooltip("Risk116 only. Pedestrian risk tolerance profile, read at the start of each episode.")]
        [SerializeField] private float riskToleranceAlpha = PedestrianRiskAlphaObservationV7.DefaultAlpha;
        private float episodeRiskToleranceAlpha = PedestrianRiskAlphaObservationV7.DefaultAlpha;
        private RiskAlphaTrialProfile alphaTrialProfile;
        [Tooltip("Opt-in deterministic history timestamp arithmetic; pair with the versioned V3 dataset.")]
        [SerializeField] private bool stableMotionHistoryClock;
        [Tooltip("V7 VR recording only: label six hand actions from tracked Pico controllers, never predicted/neutral hands.")]
        [SerializeField] private bool recordTrackedHandActions;
        public bool RecordsTrackedHandActions => UsesMultiVehicle && recordTrackedHandActions;
        public bool LastHandTargetsTracked { get; private set; }
        public Vector3 LastLeftHandActionLocal { get; private set; }
        public Vector3 LastRightHandActionLocal { get; private set; }
        public bool StableMotionHistoryClock => stableMotionHistoryClock;
        public bool UsesVehicleHandsObservations => observationSchemaVersion >= 2;
        public bool UsesMotionHistory => observationSchemaVersion == 5;
        public bool UsesMultiVehicle => observationSchemaVersion == 6 || IncludesCurrentFacing;
        public bool IncludesCurrentFacing => observationSchemaVersion == 7 || UsesForecastRisk;
        public bool UsesManeuverForecast => observationSchemaVersion == 9;
        public bool UsesRiskToleranceAlpha => observationSchemaVersion == PedestrianRiskAlphaObservationV7.SchemaVersion;
        public bool UsesForecastRisk => observationSchemaVersion == 8 || UsesManeuverForecast || UsesRiskToleranceAlpha;
        private PedestrianManeuverObservationV7 maneuverObservations;
        public bool PredictsHands => observationSchemaVersion >= 4;
        public int InputActionCount => PredictsHands ? PedestrianObservationBuilderV5.ActionSize : ContinuousActionCount;
        public int InputObservationSize => UsesRiskToleranceAlpha ? PedestrianRiskAlphaObservationV7.ObservationSize : UsesManeuverForecast ? PedestrianManeuverObservationV7.Size : UsesForecastRisk ? PedestrianRiskObservationV7.ObservationSize : IncludesCurrentFacing ? PedestrianObservationBuilderV7.FacingObservationSize : UsesMultiVehicle ? PedestrianObservationBuilderV7.ObservationSize : UsesMotionHistory ? MotionHistory42.Size : PredictsHands ? PedestrianObservationBuilderV5.ObservationSize : observationSchemaVersion == 3 ? PedestrianObservationBuilderV3.ObservationSize
            : UsesVehicleHandsObservations ? PedestrianObservationBuilderV2.ObservationSize : ObservationSize;
        public string ObservationSchemaId => UsesRiskToleranceAlpha ? PedestrianRiskAlphaObservationV7.SchemaId : UsesManeuverForecast ? PedestrianManeuverObservationV7.Schema : UsesForecastRisk ? PedestrianRiskObservationV7.SchemaId : IncludesCurrentFacing ? PedestrianObservationBuilderV7.FacingSchemaId : UsesMultiVehicle ? PedestrianObservationBuilderV7.SchemaId : UsesMotionHistory ? MotionHistory42.SchemaId : PredictsHands ? PedestrianObservationBuilderV5.SchemaId : observationSchemaVersion == 3 ? PedestrianObservationBuilderV3.SchemaId
            : UsesVehicleHandsObservations ? PedestrianObservationBuilderV2.SchemaId : "legacy25_v1";

        private JoystickLocomotionInput joystickInput;
        private AgentLocomotionInput agentInput;
        private bool episodeHasBegun;
        private bool scriptedExpertEnabled;
        private bool scriptedCrossingCommitted;
        private float[] latestObservations = new float[ObservationSize];
        private readonly MotionHistory42 motionHistory = new MotionHistory42();

        public Vector2 LastVelocityAction { get; private set; }
        public bool ScriptedExpertEnabled { get { return scriptedExpertEnabled; } }
        public event Action<PedestrianDecisionSample> DecisionSampled;
        public event Action EpisodeBeginning;
        public bool IsConfigured
        {
            get
            {
                return player != null &&
                       trialManager != null &&
                       scenarioManager != null &&
                       crossingReward != null &&
                       goalTransform != null;
            }
        }

        public override void Initialize()
        {
            ResolveReferences();
            if (observationSchemaVersion < 1 || observationSchemaVersion > PedestrianRiskAlphaObservationV7.SchemaVersion)
                throw new InvalidOperationException("Unsupported pedestrian observation schema.");
            if (UsesVehicleHandsObservations)
            {
                var behavior = GetComponent<BehaviorParameters>();
                if (behavior.BrainParameters.VectorObservationSize != InputObservationSize ||
                    behavior.BrainParameters.ActionSpec.NumContinuousActions != InputActionCount ||
                    behavior.BehaviorName != (UsesRiskToleranceAlpha ? PedestrianRiskAlphaObservationV7.BehaviorName : UsesManeuverForecast ? PedestrianManeuverObservationV7.Behavior : UsesForecastRisk ? PedestrianRiskObservationV7.BehaviorName : IncludesCurrentFacing ? PedestrianObservationBuilderV7.FacingBehaviorName : UsesMultiVehicle ? PedestrianObservationBuilderV7.BehaviorName : UsesMotionHistory ? MotionHistory42.BehaviorName : PredictsHands ? PedestrianObservationBuilderV5.BehaviorName : observationSchemaVersion == 3
                        ? PedestrianObservationBuilderV3.BehaviorName : PedestrianObservationBuilderV2.BehaviorName))
                    throw new InvalidOperationException("VehicleHands requires matching versioned Behavior Parameters.");
            }
            latestObservations = new float[InputObservationSize];
            CaptureRiskToleranceAlpha();
            if (UsesRiskToleranceAlpha) TryGetComponent(out alphaTrialProfile);
            joystickInput = CreateJoystickInput();
            agentInput = new AgentLocomotionInput();
            scriptedExpertEnabled =
                ReadPositiveIntArgument("--collectExpertTrials=") > 0;
            MaxStep = 0;

            if (player != null)
            {
                player.SetLocomotionInput(agentInput);
            }
        }

        protected override void OnEnable()
        {
            base.OnEnable();
            if (player != null && agentInput != null)
            {
                player.SetLocomotionInput(agentInput);
            }
        }

        protected override void OnDisable()
        {
            if (player != null)
            {
                player.SetLocomotionInput(null);
            }

            base.OnDisable();
        }

        public void Configure(
            PlayerController newPlayer,
            TrialManager newTrialManager,
            ScenarioManager newScenarioManager,
            CrossingRewardBase newCrossingReward,
            Transform newGoalTransform)
        {
            player = newPlayer;
            trialManager = newTrialManager;
            scenarioManager = newScenarioManager;
            crossingReward = newCrossingReward;
            goalTransform = newGoalTransform;
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            ResolveReferences();
            latestObservations = BuildCurrentObservations();
            if (alphaTrialProfile != null && alphaTrialProfile.isActiveAndEnabled)
                alphaTrialProfile.Observe(latestObservations);
            for (int i = 0; i < latestObservations.Length; i++)
            {
                sensor.AddObservation(latestObservations[i]);
            }
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            if (agentInput == null)
            {
                agentInput = new AgentLocomotionInput();
            }

            // Component Awake/OnEnable order differs between Editor and a
            // standalone build. Reassert ownership here so PlayerController's
            // keyboard fallback cannot replace the Agent input after init.
            if (player != null)
            {
                player.SetLocomotionInput(agentInput);
            }

            ActionSegment<float> continuous = actions.ContinuousActions;
            Vector2 velocityAction = continuous.Length >= ContinuousActionCount
                ? new Vector2(continuous[0], continuous[1])
                : Vector2.zero;
            LastVelocityAction = ClampVelocityAction(velocityAction);
            agentInput.Set(LastVelocityAction);
            if (UsesMotionHistory)
                motionHistory.RecordAction(trialManager != null ? trialManager.ElapsedSeconds : Time.time, LastVelocityAction);
            if (PredictsHands)
            {
                if (continuous.Length != InputActionCount) throw new InvalidOperationException("V5 requires eight actions.");
                var hands = GetComponent<PredictedHandPose>();
                if (hands != null && !RecordsTrackedHandActions) hands.Apply(continuous);
            }

            bool movingBackward = false;
            Vector3 desiredVelocity = player != null
                ? player.ResolveDesiredVelocity(
                    LastVelocityAction,
                    out movingBackward)
                : Vector3.zero;

            Action<PedestrianDecisionSample> sampleHandler = DecisionSampled;
            if (sampleHandler != null && player != null)
            {
                float[] observations =
                    (UsesRiskToleranceAlpha ? PedestrianRiskAlphaObservationV7.AreFinite(latestObservations) : UsesManeuverForecast ? PedestrianManeuverObservationV7.AreFinite(latestObservations) : UsesForecastRisk ? PedestrianRiskObservationV7.AreFinite(latestObservations) : UsesMultiVehicle ? PedestrianObservationBuilderV7.AreFinite(latestObservations, IncludesCurrentFacing) : UsesMotionHistory ? MotionHistory42.AreFinite(latestObservations) : PredictsHands ? PedestrianObservationBuilderV5.AreFinite(latestObservations) : observationSchemaVersion == 3 ? PedestrianObservationBuilderV3.AreFinite(latestObservations)
                        : UsesVehicleHandsObservations ? PedestrianObservationBuilderV2.AreFinite(latestObservations)
                        : PedestrianObservationBuilder.AreFinite(latestObservations))
                    ? latestObservations
                    : BuildCurrentObservations();
                int facingIndex = UsesForecastRisk ? PedestrianRiskObservationV7.FacingIndex : PedestrianObservationBuilderV7.ObservationSize;
                sampleHandler(new PedestrianDecisionSample(
                    observations,
                    player.transform.position,
                    player.CurrentVelocity,
                    LastVelocityAction,
                    desiredVelocity,
                    IncludesCurrentFacing ? new Vector3(observations[facingIndex], 0f, observations[facingIndex+1]) : player.FacingDirection,
                    movingBackward));
            }

            if (crossingReward == null)
            {
                return;
            }

            float reward = crossingReward.ConsumePendingReward();
            if (!Mathf.Approximately(reward, 0f))
            {
                AddReward(reward);
            }

            if (!crossingReward.EpisodeEnded)
            {
                return;
            }

            agentInput.Set(Vector2.zero);
            crossingReward.AcknowledgeEpisodeEnd();
            EndEpisode();
        }

        public override void OnEpisodeBegin()
        {
            CaptureRiskToleranceAlpha();
            if (agentInput != null)
            {
                agentInput.Set(Vector2.zero);
            }

            LastVelocityAction = Vector2.zero;
            LastHandTargetsTracked = false;
            motionHistory.Reset();
            if (PredictsHands) GetComponent<PredictedHandPose>()?.ResetPose();
            scriptedCrossingCommitted = false;
            Action episodeHandler = EpisodeBeginning;
            if (episodeHandler != null)
            {
                episodeHandler();
            }

            if (!episodeHasBegun)
            {
                episodeHasBegun = true;
                return;
            }

            if (trialManager != null)
            {
                trialManager.RequestReset();
            }
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            if (joystickInput == null)
            {
                joystickInput = CreateJoystickInput();
            }

            Vector2 command;
            if (player != null && player.RoomScaleControlActive)
            {
                // Label the real movement; PlayerController must not replay it.
                command = ClampVelocityAction(player.CurrentVelocityCommand);
            }
            else if (scriptedExpertEnabled)
            {
                command = ScriptedExpertPolicy.ResolveVelocityAction(
                    scriptedCrossingCommitted,
                    scenarioManager != null
                        ? scenarioManager.ActiveVehicle
                        : null);
                if (command.x > 0f)
                {
                    scriptedCrossingCommitted = true;
                }
            }
            else
            {
                command = joystickInput.VelocityCommand;
            }

            ActionSegment<float> continuous = actionsOut.ContinuousActions;
            continuous[0] = command.x;
            continuous[1] = command.y;
            if (PredictsHands)
            {
                // Heuristic fallback is a neutral pose, not invented human labels.
                Vector3 left = PredictedHandPose.NeutralLeft / PredictedHandPose.Scale, right = PredictedHandPose.NeutralRight / PredictedHandPose.Scale;
                Vector3 trackedLeft=Vector3.zero,trackedRight=Vector3.zero;
                LastHandTargetsTracked = RecordsTrackedHandActions && TryReadTrackedHandActions(out trackedLeft,out trackedRight);
                if (LastHandTargetsTracked)
                {
                    // These are actual current controller targets in pedestrian-root coordinates.
                    left=trackedLeft/PredictedHandPose.Scale;right=trackedRight/PredictedHandPose.Scale;
                }
                LastLeftHandActionLocal=left*PredictedHandPose.Scale;
                LastRightHandActionLocal=right*PredictedHandPose.Scale;
                continuous[2]=left.x; continuous[3]=left.y; continuous[4]=left.z;
                continuous[5]=right.x; continuous[6]=right.y; continuous[7]=right.z;
            }
        }

        public bool TryReadTrackedHandActions(out Vector3 leftLocal,out Vector3 rightLocal)
        {
            leftLocal=rightLocal=Vector3.zero;
            if(!RecordsTrackedHandActions)return false;
            var controls=GetComponent<PicoControllerTeleop>();
            if(controls==null||!controls.isActiveAndEnabled)return false;
            controls.RefreshHandsForLogging();
            if(!controls.LeftTracked||!controls.RightTracked)return false;
            leftLocal=transform.InverseTransformPoint(controls.LeftPosition);
            rightLocal=transform.InverseTransformPoint(controls.RightPosition);
            // Reject out-of-range poses instead of silently clipping the recorded target.
            return ValidHandTarget(leftLocal)&&ValidHandTarget(rightLocal);
        }
        private static bool ValidHandTarget(Vector3 p)
        {
            return !float.IsNaN(p.x)&&!float.IsNaN(p.y)&&!float.IsNaN(p.z)&&
                !float.IsInfinity(p.x)&&!float.IsInfinity(p.y)&&!float.IsInfinity(p.z)&&
                Mathf.Abs(p.x)<=PredictedHandPose.Scale&&Mathf.Abs(p.y)<=PredictedHandPose.Scale&&Mathf.Abs(p.z)<=PredictedHandPose.Scale;
        }

        public static Vector2 ClampVelocityAction(Vector2 action)
        {
            float x = float.IsNaN(action.x) || float.IsInfinity(action.x)
                ? 0f
                : Mathf.Clamp(action.x, -1f, 1f);
            float z = float.IsNaN(action.y) || float.IsInfinity(action.y)
                ? 0f
                : Mathf.Clamp(action.y, -1f, 1f);
            return Vector2.ClampMagnitude(new Vector2(x, z), 1f);
        }

        private void ResolveReferences()
        {
            if (player == null)
            {
                player = GetComponent<PlayerController>();
            }

            if (trialManager == null)
            {
                trialManager = FindAnyObjectByType<TrialManager>();
            }

            if (scenarioManager == null)
            {
                scenarioManager = FindAnyObjectByType<ScenarioManager>();
            }

            if (crossingReward == null)
            {
                crossingReward = FindAnyObjectByType<CrossingRewardBase>();
            }

            if (goalTransform == null)
            {
                GoalTrigger goal = FindAnyObjectByType<GoalTrigger>();
                if (goal != null)
                {
                    goalTransform = goal.transform;
                }
            }
        }

        private void CaptureRiskToleranceAlpha()
        {
            if (!UsesRiskToleranceAlpha) return;
            if (!PedestrianRiskAlphaObservationV7.IsValidAlpha(riskToleranceAlpha))
                throw new InvalidOperationException("Risk tolerance alpha must be in [0, 1].");
            episodeRiskToleranceAlpha = riskToleranceAlpha;
            // Invalidate any cached sample from the previous episode.
            latestObservations = Array.Empty<float>();
        }

        private float[] BuildCurrentObservations()
        {
            if (UsesMultiVehicle)
            {
                float[] snapshot = PedestrianObservationBuilderV7.Build(player, scenarioManager, goalTransform, IncludesCurrentFacing, !UsesForecastRisk);
                if (!UsesForecastRisk) return snapshot;
                float[] risk = PedestrianRiskObservationV7.Build(snapshot);
                if (UsesRiskToleranceAlpha)
                {
                    float alpha = alphaTrialProfile != null && alphaTrialProfile.isActiveAndEnabled ?
                        alphaTrialProfile.Alpha : episodeRiskToleranceAlpha;
                    return PedestrianRiskAlphaObservationV7.Build(risk, alpha);
                }
                if (!UsesManeuverForecast) return risk;
                maneuverObservations ??= new PedestrianManeuverObservationV7();
                return maneuverObservations.Build(risk, player.transform.position, player.CurrentVelocity,
                    trialManager != null ? trialManager.TrialStartPosition.x : player.transform.position.x);
            }
            if(UsesMotionHistory)
            {
                motionHistory.SetStableClock(stableMotionHistoryClock);
                return PedestrianObservationBuilderV6.Build(motionHistory,player,trialManager,scenarioManager,goalTransform);
            }
            return PredictsHands ? PedestrianObservationBuilderV5.Build(player,trialManager,scenarioManager,goalTransform)
                : observationSchemaVersion==3 ? PedestrianObservationBuilderV3.Build(player,trialManager,scenarioManager,goalTransform)
                : UsesVehicleHandsObservations ? PedestrianObservationBuilderV2.Build(player,trialManager,scenarioManager,goalTransform)
                : PedestrianObservationBuilder.Build(player,trialManager,scenarioManager,goalTransform);
        }

        private JoystickLocomotionInput CreateJoystickInput()
        {
            float walkScale = player != null && player.RunSpeed > 0f
                ? Mathf.Clamp01(player.WalkSpeed / player.RunSpeed)
                : 0.5f;
            return new JoystickLocomotionInput(walkScale);
        }

        private static int ReadPositiveIntArgument(string prefix)
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                if (!arguments[i].StartsWith(
                    prefix,
                    StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string value = arguments[i].Substring(prefix.Length);
                return int.TryParse(value, out int parsed)
                    ? Mathf.Max(0, parsed)
                    : 0;
            }

            return 0;
        }

        private sealed class AgentLocomotionInput : ILocomotionInput
        {
            public Vector2 VelocityCommand { get; private set; }

            public void Set(Vector2 velocityCommand)
            {
                VelocityCommand = ClampVelocityAction(velocityCommand);
            }
        }
    }
}
