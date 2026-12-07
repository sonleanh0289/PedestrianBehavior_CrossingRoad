using HumanCrossing.Trials;
using Unity.MLAgents;
using UnityEngine;

namespace HumanCrossing.Training
{
    [AddComponentMenu("Human Crossing/Training/Basic Crossing Reward V5 (Safety First)")]
    public sealed class BasicCrossingRewardV5 : CrossingRewardBase
    {
        public const float SuccessReward = .5f;
        public const float CollisionPenalty = -5f;
        public const string TerminalRewardCurriculumParameter = "v7_terminal_reward_fraction";
        public const float MaxSuccessBonus = .3f;
        public const float MaxExtraCollisionPenalty = 1f;
        public const float EnvironmentFailurePenalty = -3f;
        public const float TimePenaltyPerSecond = -.001f;
        public const float ProgressPerMeter = .02f;
        public const float ProgressBudget = .2f;
        [SerializeField] private Transform coordinateFrame;
        [SerializeField, Min(.1f)] private float roadHalfWidth = 4f;
        [SerializeField, Min(.1f)] private float riskHorizonSeconds = 1.5f;
        [SerializeField, Min(0f)] private float riskPenaltyPerSecond = .6f;
        [Header("Optional distance-away penalty (disabled in existing scenes)")]
        [SerializeField] private Transform distancePenaltyGoal;
        [SerializeField, Min(0f)] private float distanceAwayPenaltyPerMeter;
        [SerializeField, Min(0f)] private float distanceAwayGraceMeters = .5f;
        [Header("Optional extra lateral corridor cost (old scenes default off)")]
        [SerializeField, Min(0f)] private float extraLateralMaximumPenaltyPerSecond;
        [SerializeField, Min(.1f)] private float lateralFreeHalfWidthMeters = 3f;
        [SerializeField, Min(.1f)] private float lateralPenaltySoftnessMeters = 3f;
        [Header("Optional progressive rear-X cost (old scenes default off)")]
        [SerializeField, Min(0f)] private float rearXPenaltyPerSquaredMeter;
        [SerializeField, Min(0f)] private float rearXGraceMeters = .75f;
        [SerializeField] private bool useTerminalRewardCurriculum;
        [SerializeField] private bool useFixedFinalTerminalReward;
        [SerializeField] private bool replaceCorridorShapingWithForbiddenZones;
        private Vector3 start;
        private float bestProgress;
        private float initialGoalDistance, maximumGoalDistance;
        private float maximumRearXExcess;
        private float terminalRewardFraction;
        private float loggedTerminalRewardFraction = -1f;
        private Transform Frame => coordinateFrame != null ? coordinateFrame : transform;

        public void ConfigureFrame(Transform frame) => coordinateFrame = frame;
        public void EnableTerminalRewardCurriculum() => useTerminalRewardCurriculum = true;
        public void EnableFixedFinalTerminalReward() => useFixedFinalTerminalReward = true;
        public void DisableSoftCorridorForForbiddenZones() => replaceCorridorShapingWithForbiddenZones = true;
        public void ConfigureExtraLateralPenalty(float maximumRate,float halfWidth,float softness)
        {
            if(float.IsNaN(maximumRate)||float.IsInfinity(maximumRate)||maximumRate<0f||
               float.IsNaN(halfWidth)||float.IsInfinity(halfWidth)||halfWidth<=0f||
               float.IsNaN(softness)||float.IsInfinity(softness)||softness<=0f)
                throw new System.ArgumentException("Invalid lateral corridor parameters");
            extraLateralMaximumPenaltyPerSecond=maximumRate;lateralFreeHalfWidthMeters=halfWidth;lateralPenaltySoftnessMeters=softness;
        }
        public void ConfigureDistanceAwayPenalty(Transform goal, float penaltyPerMeter, float graceMeters)
        {
            if (goal == null || penaltyPerMeter < 0 || graceMeters < 0) throw new System.ArgumentException("Invalid distance penalty settings");
            distancePenaltyGoal = goal; distanceAwayPenaltyPerMeter = penaltyPerMeter; distanceAwayGraceMeters = graceMeters;
        }

        public void ConfigureProgressiveRearXPenalty(float coefficient, float graceMeters)
        {
            if (float.IsNaN(coefficient) || float.IsInfinity(coefficient) || coefficient < 0f ||
                float.IsNaN(graceMeters) || float.IsInfinity(graceMeters) || graceMeters < 0f)
                throw new System.ArgumentException("Invalid progressive rear-X penalty settings");
            rearXPenaltyPerSquaredMeter = coefficient;
            rearXGraceMeters = graceMeters;
        }

        protected override void OnRewardEpisodeStarted(float unusedWorldX)
        {
            start = Frame.InverseTransformPoint(Player.transform.position);
            bestProgress = 0f;
            maximumRearXExcess = 0f;
            terminalRewardFraction = useFixedFinalTerminalReward ? 1f : 0f;
            if (useTerminalRewardCurriculum && Academy.IsInitialized && Academy.Instance.IsCommunicatorOn)
            {
                // Latch on episode start so a curriculum update never changes the
                // outcome's charge partway through a trial.
                terminalRewardFraction = ClampTerminalFraction(Academy.Instance.EnvironmentParameters
                    .GetWithDefault(TerminalRewardCurriculumParameter, 0f));
                if (terminalRewardFraction != loggedTerminalRewardFraction)
                {
                    loggedTerminalRewardFraction = terminalRewardFraction;
                    Debug.Log(System.FormattableString.Invariant(
                        $"V7_TERMINAL_REWARD fraction={terminalRewardFraction} success={TerminalRewardAt(TrialOutcome.Success, terminalRewardFraction)} collision={TerminalRewardAt(TrialOutcome.Collision, terminalRewardFraction)}"), this);
                }
            }
            if (distanceAwayPenaltyPerMeter > 0f && distancePenaltyGoal == null)
                throw new System.InvalidOperationException("Distance-away penalty needs a goal transform");
            initialGoalDistance = maximumGoalDistance = distancePenaltyGoal != null ? PlanarDistance(Player.transform.position, distancePenaltyGoal.position) : 0f;
        }

        protected override float EvaluateStepReward(float dt)
        {
            Vector3 pos = Player.transform.position, velocity = Player.CurrentVelocity;
            Vector3 local = Frame.InverseTransformPoint(pos);
            float nextProgress = Mathf.Max(bestProgress, Mathf.Clamp((local.x - start.x) * ProgressPerMeter, 0f, ProgressBudget));
            float progress = nextProgress - bestProgress;
            bestProgress = nextProgress;
            float risk = 0f;
            if (Mathf.Abs(local.x) < roadHalfWidth && ScenarioManager != null)
                foreach (var entry in ScenarioManager.Vehicles)
                {
                    var car = entry.Vehicle;
                    if (car == null || car.SpeedMps < .15f) continue;
                    Vector3 relative = car.transform.InverseTransformDirection(pos - car.transform.position);
                    Vector3 relativeVelocity = car.transform.InverseTransformDirection(velocity - car.Velocity);
                    float eta = TimeToFootprint(relative, relativeVelocity,
                        car.Dimensions.width * .5f + .45f, car.Dimensions.length * .5f + .45f, riskHorizonSeconds);
                    risk = Mathf.Max(risk, 1f - eta / riskHorizonSeconds);
                }

            // No idle penalty or safe-per-frame bonus. Mild preference for demo-like walking
            // only when clear of traffic; do not penalize speeding up to leave danger.
            velocity.y = 0f;
            float fast = risk <= 0f ? .02f * Mathf.Clamp01((velocity.magnitude - 1.5f) / 3f) : 0f;
            float distancePenalty = 0f;
            if (distanceAwayPenaltyPerMeter > 0f && distancePenaltyGoal != null)
                distancePenalty = DistanceAwayPenalty.Evaluate(PlanarDistance(pos,distancePenaltyGoal.position),initialGoalDistance,
                    ref maximumGoalDistance,distanceAwayGraceMeters,distanceAwayPenaltyPerMeter);
            float core = progress + distancePenalty + dt * (TimePenaltyPerSecond - riskPenaltyPerSecond * risk - fast);
            if (replaceCorridorShapingWithForbiddenZones) return core;
            float rearXPenalty = ProgressiveRearXPenalty.Evaluate(local.x, start.x,
                ref maximumRearXExcess, rearXGraceMeters, rearXPenaltyPerSquaredMeter);
            // Keep the original order of operations for existing reward variants.
            return progress + distancePenalty + rearXPenalty + dt * (TimePenaltyPerSecond - riskPenaltyPerSecond * risk - fast)
                + WideCorridorPenalty.Evaluate(local, start, dt, halfWidth: 3f)
                + LateralCorridorPenalty.Evaluate(local.z-start.z,dt,lateralFreeHalfWidthMeters,lateralPenaltySoftnessMeters,extraLateralMaximumPenaltyPerSecond);
        }

        private static float PlanarDistance(Vector3 a,Vector3 b) => Vector2.Distance(new Vector2(a.x,a.z),new Vector2(b.x,b.z));

        // Short-horizon constant-velocity approximation, oriented with each vehicle.
        // Returns horizon for a miss, zero for current footprint overlap.
        public static float TimeToFootprint(Vector3 relative, Vector3 velocity, float halfX, float halfZ, float horizon)
        {
            float first = 0f, last = horizon;
            return ClipAxis(relative.x, velocity.x, halfX, ref first, ref last) &&
                ClipAxis(relative.z, velocity.z, halfZ, ref first, ref last) ? first : horizon;
        }

        private static bool ClipAxis(float p, float v, float half, ref float first, ref float last)
        {
            if (Mathf.Abs(v) < .0001f) return Mathf.Abs(p) <= half;
            float a = (-half - p) / v, b = (half - p) / v;
            first = Mathf.Max(first, Mathf.Min(a, b));
            last = Mathf.Min(last, Mathf.Max(a, b));
            return first <= last;
        }

        protected override float EvaluateTerminalReward(TrialOutcome outcome) =>
            TerminalRewardAt(outcome, terminalRewardFraction);

        private static float ClampTerminalFraction(float fraction) =>
            float.IsNaN(fraction) || float.IsInfinity(fraction) ? 0f : Mathf.Clamp01(fraction);

        public static float TerminalRewardAt(TrialOutcome outcome, float fraction)
        {
            fraction = ClampTerminalFraction(fraction);
            return outcome == TrialOutcome.Success ? SuccessReward + MaxSuccessBonus * fraction :
                outcome == TrialOutcome.Collision ? CollisionPenalty - MaxExtraCollisionPenalty * fraction : 0f;
        }
    }

    public static class DistanceAwayPenalty
    {
        // Only newly exceeded distance beyond the initial-distance grace is penalized.
        // No per-frame cost when waiting and no reward for returning toward the goal.
        public static float Evaluate(float distance,float initial,ref float previousMaximum,float grace,float perMeter)
        {
            float boundary = initial + Mathf.Max(0f,grace);
            float oldExcess = Mathf.Max(0f,previousMaximum - boundary);
            previousMaximum = Mathf.Max(previousMaximum,distance);
            float newExcess = Mathf.Max(0f,previousMaximum - boundary);
            return -Mathf.Max(0f,perMeter)*(newExcess-oldExcess);
        }
    }
    public static class ProgressiveRearXPenalty
    {
        // Charge only the growth in squared rearward excursion. No per-second charge
        // while waiting and no payout for returning or revisiting an old position.
        public static float Evaluate(float localX, float startX, ref float maxExcess, float grace, float coefficient)
        {
            if (coefficient <= 0f || float.IsNaN(localX) || float.IsInfinity(localX)) return 0f;
            float excess = Mathf.Max(0f, startX - localX - grace);
            if (excess <= maxExcess) return 0f;
            float penalty = -coefficient * (excess - maxExcess) * (excess + maxExcess);
            maxExcess = excess;
            return penalty;
        }
    }
    public static class LateralCorridorPenalty
    {
        public static float Evaluate(float offset,float dt,float halfWidth,float softness,float maximumRate)
        {
            float excess=Mathf.Max(0f,Mathf.Abs(offset)-Mathf.Max(0f,halfWidth));
            float ratio=excess/Mathf.Max(.001f,softness);
            return -Mathf.Max(0f,maximumRate)*Mathf.Clamp01(ratio*ratio)*Mathf.Max(0f,dt);
        }
    }
}
