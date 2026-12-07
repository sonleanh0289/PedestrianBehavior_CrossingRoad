using System;
using System.Collections.Generic;
using HumanCrossing.Events;
using HumanCrossing.Input;
using HumanCrossing.Logging;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Vehicle;
using UnityEngine;
using UnityEngine.InputSystem;

namespace HumanCrossing.Trials
{
    public sealed class TrialManager : MonoBehaviour
    {
        [SerializeField] private ScenarioManager scenarioManager;
        [SerializeField] private DataManager dataManager;
        [SerializeField] private PlayerController player;
        [SerializeField] private Transform pedestrianStart;
        [SerializeField] private RoadEntryTrigger roadEntryTrigger;
        [SerializeField, Min(0f)] private float automaticResetDelay = 2f;
        [Tooltip("Observation-only test: no timeout or failure termination; only reaching the goal ends a trial. Manual reset remains available.")]
        [SerializeField] private bool successOnlyCompletion;
        [Tooltip("Skip only the time limit; collision and task-safety failures still end the trial normally.")]
        [SerializeField] private bool disableTimeout;
        private readonly HashSet<TrialOutcome> nonterminalFailures = new HashSet<TrialOutcome>();
        public bool SuccessOnlyCompletion => successOnlyCompletion;
        public bool TimeoutDisabled => disableTimeout || successOnlyCompletion;
        public bool CollisionObserved => Outcome == TrialOutcome.Collision || nonterminalFailures.Contains(TrialOutcome.Collision);
        public bool FallObserved => Outcome == TrialOutcome.Fall || nonterminalFailures.Contains(TrialOutcome.Fall);
        public bool OutOfBoundsObserved => Outcome == TrialOutcome.OutOfBounds || nonterminalFailures.Contains(TrialOutcome.OutOfBounds);

        private TrialStateMachine stateMachine;
        private float trialStartedAt;
        private float resetAt;
        private int trialIndex;
        private int lastLoggedVehicleIndex;
        private int? nextEvaluationSeed;
        private (int seed, int sourceTrialIndex, int poseIndex, string kind)? trainingScenario;
        public event Action<int> TrialPreparing;
        public event Action CrossingStarted;

        public void SetNextEvaluationSeed(int seed) { nextEvaluationSeed = seed; }
        internal void SetTrainingScenario(int seed, int sourceTrialIndex, int poseIndex, string kind)
        {
            trainingScenario = (seed, sourceTrialIndex, poseIndex, kind);
        }
        public bool IsRemoteReplica { get; private set; }
        private TrialState remoteState;
        private float remoteElapsed;

        public TrialState State { get { return IsRemoteReplica ? remoteState : stateMachine.State; } }
        public TrialOutcome Outcome { get; private set; }
        public string CompletionReason { get; private set; } = "";
        public Vector3 TrialStartPosition { get; private set; }
        public TrialContext CurrentContext { get; private set; }
        public float ElapsedSeconds
        {
            get
            {
                if (IsRemoteReplica) return remoteElapsed;
                return State == TrialState.Running
                    ? Mathf.Max(0f, Time.time - trialStartedAt)
                    : Mathf.Max(0f, resetAt - automaticResetDelay - trialStartedAt);
            }
        }

        private void Awake()
        {
            stateMachine = new TrialStateMachine();
        }

        private void Start()
        {
            scenarioManager.VehicleSpawned += HandleVehicleSpawned;
            scenarioManager.VehicleStateChanged += HandleVehicleStateChanged;
            BeginNewTrial();
        }

        private void OnDestroy()
        {
            if (scenarioManager != null)
            {
                scenarioManager.VehicleSpawned -= HandleVehicleSpawned;
                scenarioManager.VehicleStateChanged -= HandleVehicleStateChanged;
            }
        }

        private void Update()
        {
            if (IsRemoteReplica) return;
            Keyboard keyboard = Keyboard.current;
            bool keyboardReset =
                keyboard != null && keyboard.rKey.wasPressedThisFrame;
            bool joystickReset =
                JoystickButtonUtility.WasPressedThisFrame(
                    JoystickLocomotionInput.ResetButtonNumber);
            if (keyboardReset || joystickReset)
            {
                RequestReset();
                return;
            }

            if (!TimeoutDisabled && State == TrialState.Running &&
                Time.time - trialStartedAt >= scenarioManager.Config.TimeoutSeconds)
            {
                CompleteTrial(
                    TrialState.Timeout,
                    TrialOutcome.Timeout,
                    "trial_timeout");
                return;
            }

            if (State != TrialState.Running &&
                State != TrialState.Preparing &&
                Time.time >= resetAt)
            {
                BeginNewTrial();
            }
        }

        public void BeginNewTrial()
        {
            BeginNewTrialInternal(null);
        }

        public void BeginNewTrialWithSeed(int seed)
        {
            BeginNewTrialInternal(seed);
        }

        public void RequestReset()
        {
            if (IsRemoteReplica) return;
            if (State == TrialState.Running)
            {
                dataManager.RecordEvent("trial_reset");
                dataManager.EndTrial(
                    TrialOutcome.None,
                    Mathf.Max(0f, Time.time - trialStartedAt));
            }

            MoveToResetting();
            BeginNewTrial();
        }

        public void ReportCrossingStarted()
        {
            if (IsRemoteReplica) return;
            if (State == TrialState.Running)
            {
                dataManager.RecordEvent("crossing_started");
                CrossingStarted?.Invoke();
            }
        }

        public void ReportGoalReached()
        {
            CompleteTrial(
                TrialState.Success,
                TrialOutcome.Success,
                "goal_reached");
        }

        public void ReportCollision()
        {
            CompleteTrial(
                TrialState.Collision,
                TrialOutcome.Collision,
                "collision");
        }

        public void ReportFall()
        { CompleteTrial(TrialState.Fall, TrialOutcome.Fall, "trial_fall"); }

        public void ReportOutOfBounds()
        { CompleteTrial(TrialState.OutOfBounds, TrialOutcome.OutOfBounds, "trial_out_of_bounds"); }

        public const string ForbiddenZoneReason = "trial_forbidden_zone";
        public void ReportForbiddenZone()
        { CompleteTrial(TrialState.OutOfBounds, TrialOutcome.OutOfBounds, ForbiddenZoneReason); }

        public void Configure(
            ScenarioManager newScenarioManager,
            DataManager newDataManager,
            PlayerController newPlayer,
            Transform newPedestrianStart,
            RoadEntryTrigger newRoadEntryTrigger)
        {
            scenarioManager = newScenarioManager;
            dataManager = newDataManager;
            player = newPlayer;
            pedestrianStart = newPedestrianStart;
            roadEntryTrigger = newRoadEntryTrigger;
        }

        private void BeginNewTrialInternal(int? seedOverride)
        {
            if (IsRemoteReplica) return;
            if (stateMachine == null)
            {
                stateMachine = new TrialStateMachine();
            }

            if (State == TrialState.Running && dataManager.IsRecording)
            {
                dataManager.RecordEvent("trial_reset");
                dataManager.EndTrial(
                    TrialOutcome.None,
                    Mathf.Max(0f, Time.time - trialStartedAt));
            }

            if (State != TrialState.Preparing)
            {
                MoveToResetting();
                if (!stateMachine.TryTransitionTo(TrialState.Preparing))
                {
                    stateMachine.ResetToPreparing();
                }
            }

            trialIndex++;
            Outcome = TrialOutcome.None;
            nonterminalFailures.Clear();
            CompletionReason = "";
            lastLoggedVehicleIndex = 0;
            roadEntryTrigger.ResetForTrial();
            player.ResetTo(pedestrianStart.position);

            trainingScenario = null;
            TrialPreparing?.Invoke(trialIndex);
            TrialStartPosition = player.transform.position;
            int? evaluationSeed = nextEvaluationSeed ?? seedOverride;
            if (evaluationSeed.HasValue && trainingScenario.HasValue)
                throw new InvalidOperationException("Evaluation seed and failure retry mode cannot be combined.");
            int? selectedSeed = evaluationSeed ?? trainingScenario?.seed;
            nextEvaluationSeed = null;
            ScenarioSample sample = scenarioManager.PrepareTrial(
                trialIndex,
                selectedSeed, trainingScenario?.sourceTrialIndex);
            CurrentContext = new TrialContext(
                "S_TEST",
                "T" + trialIndex.ToString("D4"),
                sample,
                DateTime.UtcNow.ToString("O"));

            trialStartedAt = Time.time;
            resetAt = float.PositiveInfinity;
            dataManager.BeginTrial(
                CurrentContext,
                player,
                scenarioManager);
            lastLoggedVehicleIndex = scenarioManager.ActiveVehicleIndex;
            if (trainingScenario.HasValue)
            {
                var selected = trainingScenario.Value;
                int phase = (selected.sourceTrialIndex - 1) % 3;
                dataManager.RecordEvent($"failure_retry_{selected.kind}_seed_{selected.seed}_source_{selected.sourceTrialIndex}");
                Debug.Log(System.FormattableString.Invariant(
                    $"V7_FAILURE_RETRY_START trial={trialIndex} kind={selected.kind} seed={selected.seed} source={selected.sourceTrialIndex} pose={selected.poseIndex} phase={phase} vehicle={sample.vehicleArchetype.ToLogValue()} speed={sample.vehicleSpeedMps:R} distance={sample.spawnDistance:R} response={sample.vehicleResponseProfile.ToLogValue()}"), this);
            }

            if (!stateMachine.TryTransitionTo(TrialState.Running))
            {
                throw new InvalidOperationException(
                    "Could not transition trial to Running.");
            }
        }

        private void CompleteTrial(
            TrialState terminalState,
            TrialOutcome terminalOutcome,
            string eventName)
        {
            if (IsRemoteReplica) return;
            if (State != TrialState.Running)
            {
                return;
            }

            if (successOnlyCompletion && terminalOutcome != TrialOutcome.Success)
            {
                // The task guard may report a failure every frame. Keep an
                // auditable event once per failure type without spamming logs,
                // halting locomotion, or silently presenting the run as safe.
                if (nonterminalFailures.Add(terminalOutcome))
                    dataManager.RecordEvent("nonterminal_" + eventName);
                return;
            }

            if (!stateMachine.TryTransitionTo(terminalState))
            {
                return;
            }

            Outcome = terminalOutcome;
            CompletionReason = eventName;
            dataManager.RecordEvent(eventName);
            dataManager.EndTrial(
                terminalOutcome,
                Mathf.Max(0f, Time.time - trialStartedAt),
                eventName);
            if (trainingScenario.HasValue)
                Debug.Log($"V7_FAILURE_RETRY_END trial={trialIndex} kind={trainingScenario.Value.kind} seed={trainingScenario.Value.seed} outcome={terminalOutcome.ToLogValue()}", this);
            scenarioManager.StopVehicleStream();
            if (terminalOutcome.IsEnvironmentFailure()) player.HaltForEnvironmentFailure();

            resetAt = Time.time + automaticResetDelay;
        }

        private void HandleVehicleSpawned(
            ScenarioSample sample,
            int vehicleIndex)
        {
            if (State != TrialState.Running ||
                !dataManager.IsRecording ||
                vehicleIndex <= lastLoggedVehicleIndex)
            {
                return;
            }

            lastLoggedVehicleIndex = vehicleIndex;
            dataManager.RecordVehicleScenario(sample, vehicleIndex);
            dataManager.RecordEvent("vehicle_spawned");
        }

        private void HandleVehicleStateChanged(
            VehicleController vehicle,
            VehicleMotionState state)
        {
            if (State != TrialState.Running || !dataManager.IsRecording)
            {
                return;
            }

            switch (state)
            {
                case VehicleMotionState.SlowingDown:
                    dataManager.RecordEvent("vehicle_slowdown_started");
                    break;
                case VehicleMotionState.YieldBraking:
                    dataManager.RecordEvent("vehicle_yield_brake_started");
                    break;
                case VehicleMotionState.EmergencyBraking:
                    dataManager.RecordEvent("vehicle_emergency_brake");
                    break;
                case VehicleMotionState.Stopped:
                    dataManager.RecordEvent("vehicle_stopped");
                    break;
                case VehicleMotionState.Resuming:
                    dataManager.RecordEvent("vehicle_resumed");
                    break;
            }
        }

        private void MoveToResetting()
        {
            if (State == TrialState.Resetting)
            {
                return;
            }

            if (!stateMachine.TryTransitionTo(TrialState.Resetting))
            {
                stateMachine.ResetToPreparing();
            }
        }

        public void SetRemoteReplica(bool active)
        {
            if (active && !IsRemoteReplica && dataManager != null && dataManager.IsRecording)
                dataManager.EndTrial(TrialOutcome.None, ElapsedSeconds);
            IsRemoteReplica = active;
            remoteState = TrialState.Preparing;
            remoteElapsed = 0f;
        }

        public void ApplyRemoteState(TrialState state, TrialOutcome outcome,
            TrialContext context, float elapsed)
        {
            if (!IsRemoteReplica) return;
            remoteState = state;
            Outcome = outcome;
            CurrentContext = context;
            remoteElapsed = elapsed;
        }
    }
}
