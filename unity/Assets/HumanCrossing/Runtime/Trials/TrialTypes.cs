using System;
using HumanCrossing.Scenarios;

namespace HumanCrossing.Trials
{
    public enum TrialState
    {
        Preparing,
        Running,
        Success,
        Collision,
        Timeout,
        Resetting,
        // Appended: preserve the old numeric values used by saved scenes/LAN.
        Fall,
        OutOfBounds
    }

    public enum TrialOutcome
    {
        None,
        Success,
        Collision,
        Timeout,
        Fall,
        OutOfBounds
    }

    public static class TrialOutcomeNames
    {
        public static string ToLogValue(this TrialOutcome outcome)
        {
            if (outcome == TrialOutcome.None) return "reset";
            if (outcome == TrialOutcome.OutOfBounds) return "out_of_bounds";
            return outcome.ToString().ToLowerInvariant();
        }

        public static bool IsEnvironmentFailure(this TrialOutcome outcome)
        { return outcome == TrialOutcome.Fall || outcome == TrialOutcome.OutOfBounds; }
    }

    [Serializable]
    public sealed class TrialContext
    {
        public string subjectId;
        public string trialId;
        public ScenarioSample scenario;
        public string startedAtUtc;

        public TrialContext(
            string newSubjectId,
            string newTrialId,
            ScenarioSample newScenario,
            string startTimeUtc)
        {
            subjectId = newSubjectId;
            trialId = newTrialId;
            scenario = newScenario;
            startedAtUtc = startTimeUtc;
        }
    }
}
