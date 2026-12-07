using System;
using HumanCrossing.Player;
using UnityEngine;

namespace HumanCrossing.Trials
{
    [Serializable]
    public struct CrossingTaskArea
    {
        public float minimumX, maximumX, minimumZ, maximumZ, minimumY;
        public static CrossingTaskArea Default => new CrossingTaskArea {
            minimumX = -10f, maximumX = 10f, minimumZ = -20f, maximumZ = 20f, minimumY = -1f };
        public bool IsValid => minimumX < maximumX && minimumZ < maximumZ &&
            Finite(minimumX) && Finite(maximumX) && Finite(minimumZ) && Finite(maximumZ) && Finite(minimumY);

        public TrialOutcome Evaluate(Vector3 localPosition)
        {
            if (!IsValid) throw new InvalidOperationException("Invalid crossing task bounds");
            if (!Finite(localPosition.x) || !Finite(localPosition.y) || !Finite(localPosition.z)) return TrialOutcome.OutOfBounds;
            if (localPosition.y < minimumY) return TrialOutcome.Fall;
            if (localPosition.x < minimumX || localPosition.x > maximumX ||
                localPosition.z < minimumZ || localPosition.z > maximumZ) return TrialOutcome.OutOfBounds;
            return TrialOutcome.None;
        }
        private static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
    }

    /// <summary>Opt-in task boundary, independent of action choice. Never clamps actions or teleports.</summary>
    [DisallowMultipleComponent, DefaultExecutionOrder(1000)]
    public sealed class CrossingTaskSafety : MonoBehaviour
    {
        public const int Version = 1;
        [SerializeField] private PlayerController player;
        [SerializeField] private TrialManager trialManager;
        [Tooltip("Bounds use this environment-local frame, so VR yaw/recentering does not change the task area.")]
        [SerializeField] private Transform coordinateFrame;
        [SerializeField] private CrossingTaskArea taskArea = CrossingTaskArea.Default;
        [SerializeField] private bool useForbiddenZones;
        [SerializeField, Min(0.01f)] private float forbiddenRearDistance = 2f;
        [SerializeField, Min(0.01f)] private float forbiddenSideHalfWidth = 6f;
        [SerializeField] private float forbiddenCenterZ;
        public CrossingTaskArea Area => taskArea;
        public Transform CoordinateFrame => coordinateFrame != null ? coordinateFrame : transform;

        public void EnableForbiddenZones() => useForbiddenZones = true;

        public static bool InsideForbiddenZone(Vector3 local, float startX, float centerZ,
            float rearDistance, float sideHalfWidth) =>
            local.x < startX - rearDistance || Mathf.Abs(local.z - centerZ) > sideHalfWidth;

        public void Configure(PlayerController newPlayer, TrialManager newTrial, Transform frame, CrossingTaskArea area)
        {
            if (!area.IsValid) throw new ArgumentException("Invalid crossing task area");
            player = newPlayer; trialManager = newTrial; coordinateFrame = frame; taskArea = area;
        }

        private void Awake()
        {
            foreach (GameObject root in gameObject.scene.GetRootGameObjects())
            {
                if (player == null) player = root.GetComponentInChildren<PlayerController>(true);
                if (trialManager == null) trialManager = root.GetComponentInChildren<TrialManager>(true);
            }
            if (!taskArea.IsValid) { Debug.LogError("Crossing task safety has invalid bounds", this); enabled = false; }
            else Debug.Log("CROSSING_TASK_SAFETY_ACTIVE version=" + Version, this);
        }

        public TrialOutcome EvaluateWorldPosition(Vector3 worldPosition)
        { return taskArea.Evaluate(CoordinateFrame.InverseTransformPoint(worldPosition)); }

        private void LateUpdate()
        {
            if (player == null || trialManager == null || trialManager.IsRemoteReplica || trialManager.State != TrialState.Running) return;
            var local = CoordinateFrame.InverseTransformPoint(player.transform.position);
            TrialOutcome outcome = taskArea.Evaluate(local);
            if (outcome == TrialOutcome.Fall) trialManager.ReportFall();
            else if (useForbiddenZones &&
                InsideForbiddenZone(local, CoordinateFrame.InverseTransformPoint(trialManager.TrialStartPosition).x,
                    forbiddenCenterZ, forbiddenRearDistance, forbiddenSideHalfWidth))
                trialManager.ReportForbiddenZone();
            else if (outcome == TrialOutcome.OutOfBounds) trialManager.ReportOutOfBounds();
        }
    }
}
