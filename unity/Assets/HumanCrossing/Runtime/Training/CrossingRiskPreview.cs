using System.Collections.Generic;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Read-only diagnostics. Does not feed observations, set actions or add reward.</summary>
    [DisallowMultipleComponent]
    public sealed class CrossingRiskPreview : MonoBehaviour
    {
        [SerializeField] private PlayerController player;
        [SerializeField] private ScenarioManager scenario;
        [SerializeField] private TrialManager trial;
        [SerializeField] private Transform goal;
        [SerializeField, Min(.1f)] private float walkingSpeedMps = 1.4f;
        [SerializeField, Min(0f)] private float waitSeconds = .75f;
        [SerializeField, Min(.1f)] private float maxForecastSeconds = 8f;
        [SerializeField, Min(.01f)] private float clearanceBufferMeters = 1f;
        [SerializeField] private bool drawForecastGizmos = true;
        private readonly List<CrossingRiskVehicle> vehicles = new List<CrossingRiskVehicle>(8);
        private CharacterController capsule;
        private bool hasEstimate;
        private CrossingRiskPlan immediatePlan;
        private CrossingRiskResult immediate, delayed;

        public void Configure(PlayerController target, ScenarioManager traffic, TrialManager episode, Transform targetGoal)
        {
            player = target; scenario = traffic; trial = episode; goal = targetGoal;
        }

        private void Awake()
        {
            if (player != null) capsule = player.GetComponent<CharacterController>();
        }

        private void LateUpdate()
        {
            hasEstimate = player != null && scenario != null && trial != null && goal != null &&
                trial.State == TrialState.Running;
            if (!hasEstimate) return;

            vehicles.Clear();
            foreach (var entry in scenario.Vehicles)
            {
                var car = entry.Vehicle;
                if (car == null || !car.gameObject.activeInHierarchy) continue;
                var velocity = Flat(car.Velocity);
                var heading = velocity.sqrMagnitude > .0001f ? velocity.normalized :
                    Flat(car.transform.rotation * Vector3.back);
                vehicles.Add(new CrossingRiskVehicle(entry.Index, Flat(car.transform.position), velocity,
                    heading, car.Dimensions.width, car.Dimensions.length));
            }
            var scale = player.transform.lossyScale;
            float radius = capsule != null ? capsule.radius * Mathf.Max(Mathf.Abs(scale.x), Mathf.Abs(scale.z)) : .34f;
            var start = Flat(player.transform.position);
            var finish = Flat(goal.position);
            immediatePlan = new CrossingRiskPlan(start, finish, walkingSpeedMps, 0f, maxForecastSeconds, radius, clearanceBufferMeters);
            immediate = CrossingForecastRisk.Evaluate(immediatePlan, vehicles);
            delayed = CrossingForecastRisk.Evaluate(
                new CrossingRiskPlan(start, finish, walkingSpeedMps, waitSeconds, maxForecastSeconds, radius, clearanceBufferMeters),
                vehicles);
        }

        private void OnGUI()
        {
            float width = Mathf.Min(330f, Screen.width - 16f);
            if (width <= 0f) return;
            GUILayout.BeginArea(new Rect(Screen.width - width - 8f, 12f, width, 190f), GUI.skin.box);
            GUILayout.Label("DYNAMIC CROSSING RISK  |  PREVIEW");
            if (hasEstimate)
            {
                GUILayout.Label("Cross now: " + Format(immediate));
                GUILayout.Label($"Wait {waitSeconds:F2}s, then cross: " + Format(delayed));
                GUILayout.Label($"Reference walk {walkingSpeedMps:F2} m/s  |  buffer {clearanceBufferMeters:F2} m");
            }
            else GUILayout.Label("Waiting for an active crossing trial.");
            GUILayout.Label("Observed vehicles only. Score is not a probability.");
            GUILayout.Label("Enable Gizmos to see predicted vehicle footprints.");
            GUILayout.EndArea();
        }

        private static string Format(CrossingRiskResult result)
        {
            string coverage = result.CoversPlan ? "" : " (partial / unknown)";
            if (result.ValidVehicles == 0)
                return (result.SkippedVehicles == 0 ? "no tracked vehicles" : "no valid vehicle estimate") + coverage;
            return $"{result.Risk:F2}{coverage}  |  min gap {result.MinClearanceMeters:F2} m  |  #{result.ClosestVehicleId}";
        }

        private void OnDrawGizmos()
        {
            if (!Application.isPlaying || !hasEstimate || !drawForecastGizmos) return;
            var savedColor = Gizmos.color;
            var savedMatrix = Gizmos.matrix;
            float displayHorizon = Mathf.Max(immediate.ForecastSeconds, delayed.ForecastSeconds);
            Gizmos.color = Color.cyan;
            Gizmos.DrawLine(World(immediatePlan.Start, .26f), World(immediatePlan.PositionAt(immediate.ForecastSeconds), .26f));
            foreach (var car in vehicles)
            {
                if (!CrossingForecastRisk.IsValid(car)) continue;
                var heading = new Vector3(car.Forward.x, 0f, car.Forward.y);
                var rotation = Quaternion.LookRotation(heading);
                for (int sample = 1; sample <= 8; sample++)
                {
                    float t = displayHorizon * sample / 8f;
                    Gizmos.color = new Color(1f, .42f, .14f, 1f - .65f * sample / 8f);
                    // These are the predicted footprints, not hard forbidden zones.
                    Gizmos.matrix = Matrix4x4.TRS(World(car.CenterAt(t), .31f), rotation, Vector3.one);
                    Gizmos.DrawWireCube(Vector3.zero, new Vector3(car.Width, .02f, car.Length));
                }
            }
            Gizmos.matrix = savedMatrix;
            Gizmos.color = savedColor;
        }

        private static Vector2 Flat(Vector3 v) => new Vector2(v.x, v.z);
        private static Vector3 World(Vector2 v, float y) => new Vector3(v.x, y, v.y);
    }
}
