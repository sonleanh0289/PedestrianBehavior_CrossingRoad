using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>
    /// Optional Reward V3, kept separate from the active V1 component.
    /// It prevents the V2 sidewalk-timeout exploit while retaining a mild
    /// safety signal and discouraging drift away from the crosswalk.
    /// </summary>
    [AddComponentMenu("Human Crossing/Training/Basic Crossing Reward V3")]
    public sealed class BasicCrossingRewardV3 : CrossingRewardBase
    {
        [Header("Reward V3 - shaping")]
        [SerializeField] private float progressRewardPerMeter = 0.1f;
        [SerializeField] private float livingPenaltyPerSecond = -0.002f;
        [SerializeField] private float idlePenaltyPerSecond = -0.003f;
        [SerializeField] private float movementEffortPenaltyPerSecond = -0.004f;
        [SerializeField] private float lateralPenaltyPerSecond = -0.02f;
        [SerializeField] private float crosswalkHalfWidth = 3f;
        [SerializeField] private float unsafeConflictPenaltyPerSecond = -0.15f;
        [SerializeField] private float crossingStartBoundaryX = -4f;
        [SerializeField] private float idlePlanarSpeedThreshold = 0.05f;

        [Header("Reward V3 - terminal")]
        [SerializeField] private float successReward = 2f;
        [SerializeField] private float collisionPenalty = -2.5f;
        [SerializeField] private float timeoutPenalty = -1.25f;

        private BasicCrossingRewardV3Calculator calculator;
        private bool crossingCommitted;

        protected override void OnRewardEpisodeStarted(float startX)
        {
            calculator = new BasicCrossingRewardV3Calculator(
                progressRewardPerMeter,
                livingPenaltyPerSecond,
                idlePenaltyPerSecond,
                movementEffortPenaltyPerSecond,
                lateralPenaltyPerSecond,
                crosswalkHalfWidth,
                unsafeConflictPenaltyPerSecond,
                successReward,
                collisionPenalty,
                timeoutPenalty);
            crossingCommitted = false;
            calculator.BeginEpisode(startX);
        }

        protected override float EvaluateStepReward(float deltaSeconds)
        {
            if (calculator == null)
            {
                return 0f;
            }

            if (!crossingCommitted &&
                Player.transform.position.x > crossingStartBoundaryX)
            {
                crossingCommitted = true;
            }

            Vector3 velocity = Player.CurrentVelocity;
            float planarSpeed = new Vector2(velocity.x, velocity.z).magnitude;
            float normalizedSpeed = Mathf.Clamp01(
                planarSpeed / Mathf.Max(0.001f, Player.RunSpeed));
            bool unsafeConflict =
                crossingCommitted &&
                ScenarioManager != null &&
                ScenarioManager.AnyVehicleConflict;

            return calculator.EvaluateStep(
                Player.transform.position.x,
                Player.transform.position.z,
                deltaSeconds,
                IsPlanarIdle(velocity, idlePlanarSpeedThreshold),
                normalizedSpeed,
                unsafeConflict);
        }

        protected override float EvaluateTerminalReward(TrialOutcome outcome)
        {
            return calculator != null
                ? calculator.EvaluateTerminal(outcome)
                : 0f;
        }
    }

    /// <summary>
    /// Pure V3 reward calculation for EditMode tests and later tuning.
    /// </summary>
    public sealed class BasicCrossingRewardV3Calculator
    {
        private readonly float progressRewardPerMeter;
        private readonly float livingPenaltyPerSecond;
        private readonly float idlePenaltyPerSecond;
        private readonly float movementEffortPenaltyPerSecond;
        private readonly float lateralPenaltyPerSecond;
        private readonly float crosswalkHalfWidth;
        private readonly float unsafeConflictPenaltyPerSecond;
        private readonly float successReward;
        private readonly float collisionPenalty;
        private readonly float timeoutPenalty;

        private float previousX;
        private bool started;
        private bool terminalRewardIssued;

        public BasicCrossingRewardV3Calculator(
            float newProgressRewardPerMeter = 0.1f,
            float newLivingPenaltyPerSecond = -0.002f,
            float newIdlePenaltyPerSecond = -0.003f,
            float newMovementEffortPenaltyPerSecond = -0.004f,
            float newLateralPenaltyPerSecond = -0.02f,
            float newCrosswalkHalfWidth = 3f,
            float newUnsafeConflictPenaltyPerSecond = -0.15f,
            float newSuccessReward = 2f,
            float newCollisionPenalty = -2.5f,
            float newTimeoutPenalty = -1.25f)
        {
            progressRewardPerMeter = newProgressRewardPerMeter;
            livingPenaltyPerSecond = newLivingPenaltyPerSecond;
            idlePenaltyPerSecond = newIdlePenaltyPerSecond;
            movementEffortPenaltyPerSecond =
                newMovementEffortPenaltyPerSecond;
            lateralPenaltyPerSecond = newLateralPenaltyPerSecond;
            crosswalkHalfWidth = Mathf.Max(0.001f, newCrosswalkHalfWidth);
            unsafeConflictPenaltyPerSecond =
                newUnsafeConflictPenaltyPerSecond;
            successReward = newSuccessReward;
            collisionPenalty = newCollisionPenalty;
            timeoutPenalty = newTimeoutPenalty;
        }

        public void BeginEpisode(float startX)
        {
            previousX = startX;
            started = true;
            terminalRewardIssued = false;
        }

        public float EvaluateStep(
            float currentX,
            float currentZ,
            float deltaSeconds,
            bool isIdle,
            float normalizedPlanarSpeed,
            bool unsafeConflict)
        {
            if (!started || terminalRewardIssued)
            {
                return 0f;
            }

            float progressMeters = currentX - previousX;
            previousX = currentX;
            float seconds = Mathf.Max(0f, deltaSeconds);
            float speed = Mathf.Clamp01(normalizedPlanarSpeed);
            float lateralDeviation = Mathf.Clamp01(
                Mathf.Abs(currentZ) / crosswalkHalfWidth);

            float reward = progressMeters * progressRewardPerMeter;
            reward += livingPenaltyPerSecond * seconds;
            reward += movementEffortPenaltyPerSecond * speed * speed * seconds;
            reward += lateralPenaltyPerSecond * lateralDeviation * seconds;
            if (isIdle)
            {
                reward += idlePenaltyPerSecond * seconds;
            }

            if (unsafeConflict)
            {
                reward += unsafeConflictPenaltyPerSecond * seconds;
            }

            return reward;
        }

        public float EvaluateTerminal(TrialOutcome outcome)
        {
            if (!started || terminalRewardIssued)
            {
                return 0f;
            }

            terminalRewardIssued = true;
            switch (outcome)
            {
                case TrialOutcome.Success:
                    return successReward;
                case TrialOutcome.Collision:
                    return collisionPenalty;
                case TrialOutcome.Timeout:
                    return timeoutPenalty;
                default:
                    return 0f;
            }
        }
    }
}
