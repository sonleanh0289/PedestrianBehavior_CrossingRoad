using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Opt-in soft spatial shaping; never changes actions, speed or task bounds.</summary>
    [AddComponentMenu("Human Crossing/Training/Wide Soft Corridor Reward")]
    public sealed class WideCorridorCrossingReward : CrossingRewardBase
    {
        public const int Version = 1;
        [Header("Same task reward as interaction training v1")]
        [SerializeField] private float progressRewardPerMeter = .02f;
        [SerializeField] private float successReward = 1f;
        [SerializeField] private float collisionPenalty = -1f;
        [SerializeField] private float timeoutPenalty = -.5f;

        [Header("Wide soft corridor (metres, no hard constraint)")]
        [Tooltip("Environment-local frame; each episode is centered on the actual spawn position.")]
        [SerializeField] private Transform coordinateFrame;
        [SerializeField, Min(.1f)] private float freeLateralHalfWidth = 3f;
        [SerializeField, Min(.1f)] private float lateralSoftness = 3f;
        [SerializeField, Min(0f)] private float freeRetreatDistance = 3f;
        [SerializeField, Min(.1f)] private float retreatSoftness = 2f;
        [SerializeField, Min(0f)] private float maximumPenaltyPerSecond = .06f;

        private BasicCrossingRewardCalculator task;
        private Vector3 episodeStart;
        public float LastCorridorPenalty { get; private set; }
        public float EpisodeCorridorPenalty { get; private set; }
        public Vector3 EpisodeStartLocal => episodeStart;
        public Transform CoordinateFrame => coordinateFrame != null ? coordinateFrame : transform;

        public void ConfigureFrame(Transform frame) { coordinateFrame = frame; }
        private Vector3 LocalPosition => CoordinateFrame.InverseTransformPoint(Player.transform.position);

        private void Awake()
        {
            Debug.Log("WIDE_SOFT_CORRIDOR_ACTIVE version=1 halfWidth=" + freeLateralHalfWidth +
                " freeRetreat=" + freeRetreatDistance + " maxPenaltyPerSecond=" + maximumPenaltyPerSecond, this);
        }

        protected override void OnRewardEpisodeStarted(float unusedWorldStartX)
        {
            episodeStart = LocalPosition;
            task = new BasicCrossingRewardCalculator(progressRewardPerMeter, 0f, 0f,
                successReward, collisionPenalty, timeoutPenalty);
            task.BeginEpisode(episodeStart.x);
            LastCorridorPenalty = EpisodeCorridorPenalty = 0f;
        }

        protected override float EvaluateStepReward(float deltaSeconds)
        {
            if (task == null) return 0f;
            Vector3 local = LocalPosition;
            LastCorridorPenalty = WideCorridorPenalty.Evaluate(local, episodeStart, deltaSeconds,
                freeLateralHalfWidth, lateralSoftness, freeRetreatDistance, retreatSoftness,
                maximumPenaltyPerSecond);
            EpisodeCorridorPenalty += LastCorridorPenalty;
            return task.EvaluateStep(local.x, deltaSeconds, false) + LastCorridorPenalty;
        }

        protected override float EvaluateTerminalReward(TrialOutcome outcome)
        {
            return task != null ? task.EvaluateTerminal(outcome) : 0f;
        }
    }

    /// <summary>
    /// Zero cost inside a wide strip and generous rear buffer. Outside, a smooth
    /// bounded cost per simulated second. Positive local X is the crossing direction.
    /// No positive return bonus (so leaving/re-entering cannot farm shaping reward).
    /// </summary>
    public static class WideCorridorPenalty
    {
        public static float Evaluate(Vector3 localPosition, Vector3 start, float deltaSeconds,
            float halfWidth = 3f, float lateralSoftness = 3f, float freeRetreat = 3f,
            float retreatSoftness = 2f, float maximumRate = .06f)
        {
            float side = Mathf.Max(0f, Mathf.Abs(localPosition.z - start.z) - Mathf.Max(0f, halfWidth));
            float rear = Mathf.Max(0f, start.x - localPosition.x - Mathf.Max(0f, freeRetreat));
            float sideRatio = side / Mathf.Max(.001f, lateralSoftness);
            float rearRatio = rear / Mathf.Max(.001f, retreatSoftness);
            float intensity = Mathf.Clamp01(sideRatio * sideRatio + rearRatio * rearRatio);
            return -Mathf.Max(0f, maximumRate) * intensity * Mathf.Max(0f, deltaSeconds);
        }
    }
}
