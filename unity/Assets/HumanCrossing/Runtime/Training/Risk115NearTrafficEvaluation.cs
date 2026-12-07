using System;
using System.Globalization;
using HumanCrossing.Scenarios;
using UnityEngine;

namespace HumanCrossing.Training
{
    [DisallowMultipleComponent]
    public sealed class Risk115NearTrafficEvaluation : MonoBehaviour
    {
        private void Awake()
        {
            const string flag = "--risk115-first-front-eta=";
            string value = Array.Find(Environment.GetCommandLineArgs(),
                argument => argument.StartsWith(flag, StringComparison.Ordinal));
            if (value == null) return;
            if (!float.TryParse(value.Substring(flag.Length), NumberStyles.Float, CultureInfo.InvariantCulture, out float eta))
                throw new ArgumentException("Invalid Risk115 near-traffic ETA.");
            var scenario = FindAnyObjectByType<ScenarioManager>();
            if (scenario == null) throw new InvalidOperationException("Risk115 evaluation requires a ScenarioManager.");
            scenario.ConfigureFirstVehicleEtaForEvaluation(eta);
            Debug.Log(FormattableString.Invariant($"RISK115_NEAR_TRAFFIC first_front_eta_s={eta:R}"));
        }
    }
}
