using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>
    /// Wait-friendly V4: the V1 progress/terminal structure with much weaker,
    /// time-based urgency. No positive waiting reward or additional safety gate.
    /// </summary>
    [AddComponentMenu("Human Crossing/Training/Basic Crossing Reward V4 (Wait Friendly)")]
    public sealed class BasicCrossingRewardV4 : CrossingRewardBase
    {
        [Header("Reward V4 - mild time costs (per second, not per decision)")]
        [SerializeField] private float progressRewardPerMeter = 0.05f;
        [SerializeField] private float livingPenaltyPerSecond = -0.002f;
        [SerializeField] private float idlePenaltyPerSecond = -0.001f;
        [SerializeField] private float idlePlanarSpeedThreshold = 0.05f;

        [Header("Reward V4 - terminal")]
        [SerializeField] private float successReward = 1f;
        [SerializeField] private float collisionPenalty = -1f;
        [SerializeField] private float timeoutPenalty = -0.2f;

        private BasicCrossingRewardV4Calculator calculator;

        protected override void OnRewardEpisodeStarted(float startX)
        {
            calculator = new BasicCrossingRewardV4Calculator(
                progressRewardPerMeter, livingPenaltyPerSecond, idlePenaltyPerSecond,
                successReward, collisionPenalty, timeoutPenalty);
            calculator.BeginEpisode(startX);
        }

        protected override float EvaluateStepReward(float deltaSeconds)
        {
            return calculator != null
                ? calculator.EvaluateStep(Player.transform.position.x, deltaSeconds,
                    IsPlanarIdle(Player.CurrentVelocity, idlePlanarSpeedThreshold))
                : 0f;
        }

        protected override float EvaluateTerminalReward(TrialOutcome outcome)
        {
            return calculator != null ? calculator.EvaluateTerminal(outcome) : 0f;
        }
    }

    /// <summary>Pure calculation; waiting alone cannot earn positive reward.</summary>
    public sealed class BasicCrossingRewardV4Calculator
    {
        private readonly float progressRewardPerMeter;
        private readonly float livingPenaltyPerSecond;
        private readonly float idlePenaltyPerSecond;
        private readonly float successReward;
        private readonly float collisionPenalty;
        private readonly float timeoutPenalty;
        private float previousX;
        private bool started, terminalRewardIssued;

        public BasicCrossingRewardV4Calculator(
            float newProgressRewardPerMeter = 0.05f,
            float newLivingPenaltyPerSecond = -0.002f,
            float newIdlePenaltyPerSecond = -0.001f,
            float newSuccessReward = 1f,
            float newCollisionPenalty = -1f,
            float newTimeoutPenalty = -0.2f)
        {
            progressRewardPerMeter = newProgressRewardPerMeter;
            livingPenaltyPerSecond = newLivingPenaltyPerSecond;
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

        public float EvaluateStep(float currentX, float deltaSeconds, bool isIdle)
        {
            if (!started || terminalRewardIssued) return 0f;
            float progress = currentX - previousX;
            previousX = currentX;
            float seconds = Mathf.Max(0f, deltaSeconds);
            return progress * progressRewardPerMeter + livingPenaltyPerSecond * seconds
                + (isIdle ? idlePenaltyPerSecond * seconds : 0f);
        }

        public float EvaluateTerminal(TrialOutcome outcome)
        {
            if (!started || terminalRewardIssued) return 0f;
            terminalRewardIssued = true;
            switch (outcome)
            {
                case TrialOutcome.Success: return successReward;
                case TrialOutcome.Collision: return collisionPenalty;
                case TrialOutcome.Timeout: return timeoutPenalty;
                default: return 0f;
            }
        }
    }
}
