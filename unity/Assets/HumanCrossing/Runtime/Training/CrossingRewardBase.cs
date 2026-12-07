using System;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>
    /// Shared episode lifecycle for interchangeable crossing reward versions.
    /// </summary>
    public abstract class CrossingRewardBase : MonoBehaviour
    {
        [Header("Scene references")]
        [SerializeField] private TrialManager trialManager;
        [SerializeField] private PlayerController player;
        [SerializeField] private ScenarioManager scenarioManager;
        [Header("Environment failures (only when a task-safety guard is present)")]
        [SerializeField, Range(-10f, 0f)] private float environmentFailurePenalty = -1f;
        [SerializeField, Range(-10f, 0f)] private float forbiddenZonePenalty = -5f;

        private int observedResetVersion = -1;
        private bool episodeActive;
        private bool episodeEnded;
        private float pendingReward;

        public float CurrentEpisodeReward { get; private set; }
        public float LastStepReward { get; private set; }
        public bool EpisodeActive { get { return episodeActive; } }
        public bool EpisodeEnded { get { return episodeEnded; } }

        protected TrialManager TrialManager { get { return trialManager; } }
        protected PlayerController Player { get { return player; } }
        protected ScenarioManager ScenarioManager { get { return scenarioManager; } }

        public event Action<float> RewardGenerated;
        public event Action<TrialOutcome, float> EpisodeFinished;

        private void FixedUpdate()
        {
            if (trialManager == null || player == null)
            {
                return;
            }

            if (trialManager.State == TrialState.Running &&
                (!episodeActive || observedResetVersion != player.ResetVersion))
            {
                BeginEpisode();
            }

            if (!episodeActive)
            {
                return;
            }

            if (trialManager.State == TrialState.Running)
            {
                EmitReward(EvaluateStepReward(Time.fixedDeltaTime));
                return;
            }

            if (trialManager.Outcome != TrialOutcome.None)
            {
                EndEpisode(trialManager.Outcome);
            }
        }

        public void Configure(
            TrialManager newTrialManager,
            PlayerController newPlayer,
            ScenarioManager newScenarioManager = null)
        {
            trialManager = newTrialManager;
            player = newPlayer;
            scenarioManager = newScenarioManager;
        }

        public float ConsumePendingReward()
        {
            float reward = pendingReward;
            pendingReward = 0f;
            return reward;
        }

        public void AcknowledgeEpisodeEnd()
        {
            episodeEnded = false;
        }

        public static bool IsPlanarIdle(
            Vector3 velocity,
            float speedThreshold = 0.05f)
        {
            float threshold = Mathf.Max(0f, speedThreshold);
            float planarSpeedSquared =
                (velocity.x * velocity.x) +
                (velocity.z * velocity.z);
            return planarSpeedSquared <= threshold * threshold;
        }

        protected abstract void OnRewardEpisodeStarted(float startX);
        protected abstract float EvaluateStepReward(float deltaSeconds);
        protected abstract float EvaluateTerminalReward(TrialOutcome outcome);

        private void BeginEpisode()
        {
            observedResetVersion = player.ResetVersion;
            episodeActive = true;
            episodeEnded = false;
            pendingReward = 0f;
            CurrentEpisodeReward = 0f;
            LastStepReward = 0f;
            OnRewardEpisodeStarted(player.transform.position.x);
        }

        private void EndEpisode(TrialOutcome outcome)
        {
            float failure = outcome == TrialOutcome.OutOfBounds &&
                trialManager.CompletionReason == TrialManager.ForbiddenZoneReason
                ? forbiddenZonePenalty : environmentFailurePenalty;
            EmitReward(outcome.IsEnvironmentFailure() ? Mathf.Min(0f, failure) : EvaluateTerminalReward(outcome));
            episodeActive = false;
            episodeEnded = true;

            Action<TrialOutcome, float> handler = EpisodeFinished;
            if (handler != null)
            {
                handler(outcome, CurrentEpisodeReward);
            }
        }

        private void EmitReward(float reward)
        {
            LastStepReward = reward;
            pendingReward += reward;
            CurrentEpisodeReward += reward;

            Action<float> handler = RewardGenerated;
            if (handler != null)
            {
                handler(reward);
            }
        }
    }
}
