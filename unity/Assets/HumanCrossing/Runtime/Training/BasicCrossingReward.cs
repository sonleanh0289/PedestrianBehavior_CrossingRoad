using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>
    /// Reward V1. This is the original reward that produced the successful
    /// crossing baseline before the safety-first V2 experiment.
    /// </summary>
    [AddComponentMenu("Human Crossing/Training/Basic Crossing Reward V1")]
    public sealed class BasicCrossingReward : CrossingRewardBase
    {
        [Header("Reward V1 - progress")]
        [SerializeField] private float progressRewardPerMeter = 0.05f;
        [SerializeField] private float stepPenalty = -0.001f;
        [SerializeField] private float idlePenaltyPerSecond = -0.01f;
        [SerializeField] private float idlePlanarSpeedThreshold = 0.05f;

        [Header("Reward V1 - terminal")]
        [SerializeField] private float successReward = 1f;
        [SerializeField] private float collisionPenalty = -1f;
        [SerializeField] private float timeoutPenalty = -0.5f;

        private BasicCrossingRewardCalculator calculator;

        protected override void OnRewardEpisodeStarted(float startX)
        {
            calculator = new BasicCrossingRewardCalculator(
                progressRewardPerMeter,
                stepPenalty,
                idlePenaltyPerSecond,
                successReward,
                collisionPenalty,
                timeoutPenalty);
            calculator.BeginEpisode(startX);
        }

        protected override float EvaluateStepReward(float deltaSeconds)
        {
            return calculator != null
                ? calculator.EvaluateStep(
                    Player.transform.position.x,
                    deltaSeconds,
                    IsPlanarIdle(
                        Player.CurrentVelocity,
                        idlePlanarSpeedThreshold))
                : 0f;
        }

        protected override float EvaluateTerminalReward(TrialOutcome outcome)
        {
            return calculator != null
                ? calculator.EvaluateTerminal(outcome)
                : 0f;
        }
    }

    /// <summary>
    /// Pure V1 reward calculation for EditMode tests.
    /// Positive X is the direction of the goal sidewalk.
    /// </summary>
    public sealed class BasicCrossingRewardCalculator
    {
        private readonly float progressRewardPerMeter;
        private readonly float stepPenalty;
        private readonly float idlePenaltyPerSecond;
        private readonly float successReward;
        private readonly float collisionPenalty;
        private readonly float timeoutPenalty;

        private float previousX;
        private bool started;
        private bool terminalRewardIssued;

        public BasicCrossingRewardCalculator(
            float newProgressRewardPerMeter = 0.05f,
            float newStepPenalty = -0.001f,
            float newIdlePenaltyPerSecond = -0.01f,
            float newSuccessReward = 1f,
            float newCollisionPenalty = -1f,
            float newTimeoutPenalty = -0.5f)
        {
            progressRewardPerMeter = newProgressRewardPerMeter;
            stepPenalty = newStepPenalty;
            idlePenaltyPerSecond = newIdlePenaltyPerSecond;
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
            float deltaSeconds,
            bool isIdle)
        {
            if (!started || terminalRewardIssued)
            {
                return 0f;
            }

            float progressMeters = currentX - previousX;
            previousX = currentX;
            float reward =
                (progressMeters * progressRewardPerMeter) + stepPenalty;
            if (isIdle)
            {
                reward += idlePenaltyPerSecond * Mathf.Max(0f, deltaSeconds);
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
