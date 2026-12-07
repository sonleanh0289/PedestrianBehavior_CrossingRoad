using System;
using System.IO;
using HumanCrossing.Logging;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Observes the existing decision stream; never sets model inputs, actions or reward.</summary>
    [DisallowMultipleComponent]
    public sealed class Rear2ManeuverPreview : MonoBehaviour
    {
        [SerializeField] private PedestrianAgent agent;
        [SerializeField] private TrialManager trial;
        [SerializeField] private DataManager logger;
        [SerializeField] private bool visible = true;
        [SerializeField] private bool recordForecasts = true;
        private readonly Rear2ManeuverForecast forecast = new Rear2ManeuverForecast();
        private readonly Rear2ManeuverEstimate[] options = new Rear2ManeuverEstimate[Rear2ManeuverForecast.OptionCount];
        private static readonly string[] Names = { "Wait on sidewalk", "Short step back", "Walk at current pace",
            "Walk at 0.60 m/s", "Walk at 0.80 m/s", "Accelerate to 2.70 m/s" };
        private StreamWriter writer;
        private bool streamFailed;
        private int samples;
        private float currentSpeed, oldRisk;
        private bool oldCoverage;
        public int Decisions { get; private set; }
        public Rear2ForecastHint LatestHint { get; private set; }
        public Rear2ManeuverEstimate Estimate(Rear2Maneuver action) => options[(int)action];

        private void OnEnable()
        {
            if (agent != null) agent.DecisionSampled += OnDecision;
            if (logger != null) logger.TrialLogStarted += ResetTrace;
        }

        private void OnDisable()
        {
            if (agent != null) agent.DecisionSampled -= OnDecision;
            if (logger != null) logger.TrialLogStarted -= ResetTrace;
            Close();
        }

        private void ResetTrace()
        {
            Close();
            streamFailed = false;
            Decisions = samples = 0;
        }

        private void Close()
        {
            writer?.Dispose();
            writer = null;
        }

        private void OnDecision(PedestrianDecisionSample sample)
        {
            if (trial == null || trial.State != TrialState.Running || trial.IsRemoteReplica ||
                !PedestrianRiskObservationV7.AreFinite(sample.Observations)) return;
            Vector2 position = new Vector2(sample.Position.x, sample.Position.z);
            Vector2 velocity = new Vector2(sample.ActualVelocity.x, sample.ActualVelocity.z);
            forecast.Evaluate(sample.Observations, position, velocity, trial.TrialStartPosition.x, options);
            currentSpeed = velocity.magnitude;
            oldRisk = sample.Observations[111];
            oldCoverage = sample.Observations[112] > .5f;
            LatestHint = Rear2ManeuverForecast.Compare(options);
            Decisions++;
            if (recordForecasts && !streamFailed && logger != null && logger.IsRecording)
                Record(position, velocity);
        }

        private void Record(Vector2 position, Vector2 velocity)
        {
            try
            {
                if (writer == null)
                {
                    writer = new StreamWriter(Path.Combine(logger.CurrentTrialDirectory, "maneuver_preview.csv"));
                    writer.WriteLine("sample,t_s,x,z,vx,vz,old_risk,old_coverage,valid_vehicles,skipped_vehicles,hint,maneuver,eligible,observed_coverage,risk,first_contact_s,gap_m,threat_slot,merge_side");
                }
                float time = trial.ElapsedSeconds;
                int seedlessSampleIndex = samples++;
                for (int i = 0; i < options.Length; i++)
                {
                    Rear2ManeuverEstimate e = options[i];
                    string prefix = FormattableString.Invariant(
                        $"{seedlessSampleIndex},{time:R},{position.x:R},{position.y:R},{velocity.x:R},{velocity.y:R},{oldRisk:R},{oldCoverage},{forecast.TrackedVehicles},{forecast.SkippedVehicles},{LatestHint},{(Rear2Maneuver)i},{e.Eligible}");
                    writer.WriteLine(e.Eligible ? prefix + FormattableString.Invariant(
                        $",{e.ObservedCoverage},{e.Risk:R},{Number(e.FirstContact)},{Number(e.Gap)},{e.Slot},{e.MergeSide}") :
                        prefix + ",False,,,,,");
                }
                if (samples % 25 == 0) writer.Flush();
            }
            catch (IOException error)
            {
                streamFailed = true;
                Close();
                Debug.LogWarning("Rear2 Maneuver Preview trace could not be written: " + error.Message, this);
            }
        }

        private static string Number(float value) => float.IsInfinity(value) || float.IsNaN(value) ? "" :
            FormattableString.Invariant($"{value:R}");

        private void LateUpdate()
        {
            if (writer != null && (trial == null || trial.State != TrialState.Running)) Close();
        }

        private void OnGUI()
        {
            float width = Mathf.Min(368f, Screen.width - 16f);
            if (width <= 0f) return;
            float height = visible ? 256f : 34f;
            GUILayout.BeginArea(new Rect(Screen.width - width - 8f, Mathf.Max(4f, Screen.height - height - 8f), width, height),
                GUI.skin.box);
            if (GUILayout.Button(visible ? "MANEUVER PREVIEW  [-]" : "MANEUVER PREVIEW  [+]"))
                visible = !visible;
            if (visible)
            {
                GUILayout.Label("Read-only | Recovery BC still controls the pedestrian");
                if (Decisions > 0)
                {
                    GUILayout.Label($"Speed {currentSpeed:F2} m/s | Old risk {oldRisk:F2} {(oldCoverage ? "" : "(partial)")}");
                    for (int i = 0; i < options.Length; i++)
                        GUILayout.Label(Names[i] + ": " + Display(options[i]));
                    GUILayout.Label("Forecast: " + LatestHint);
                }
                else GUILayout.Label("Waiting for a policy decision...");
                GUILayout.Label("Tracked traffic only. Low score does not mean safe.");
            }
            GUILayout.EndArea();
        }

        private static string Display(Rear2ManeuverEstimate e)
        {
            if (!e.Eligible) return "not applicable";
            string hit = float.IsPositiveInfinity(e.FirstContact) ? "" : $" | contact ~{e.FirstContact:F1}s";
            return $"{e.Risk:F2}{(e.ObservedCoverage ? "" : " (partial)")}{hit}";
        }
    }
}
