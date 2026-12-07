using System;
using System.Collections;
using System.IO;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>
    /// Optional standalone-build evaluator. It is inert unless the executable
    /// receives --evaluationTrials=N.
    /// </summary>
    public sealed class EvaluationRunController : MonoBehaviour
    {
        [SerializeField] private CrossingRewardBase reward;
        [SerializeField] private TrialManager trialManager;

        private EvaluationSummary summary;
        private string outputPath;
        private int targetTrials;

        public bool EvaluationActive { get { return targetTrials > 0; } }
        public int CompletedTrials
        {
            get { return summary != null ? summary.completed_trials : 0; }
        }

        public void Configure(
            CrossingRewardBase newReward,
            TrialManager newTrialManager)
        {
            reward = newReward;
            trialManager = newTrialManager;
        }

        private void Start()
        {
            targetTrials = ReadIntArgument("--evaluationTrials=", 0);
            if (targetTrials <= 0)
            {
                enabled = false;
                return;
            }

            outputPath = ReadStringArgument(
                "--evaluationOutput=",
                Path.Combine(
                    Application.persistentDataPath,
                    "evaluation_summary.json"));
            summary = new EvaluationSummary
            {
                run_id = ReadStringArgument("--evaluationRunId=", "evaluation"),
                target_trials = targetTrials,
                seed = ReadIntArgument("--seed=", 0)
            };
            reward.EpisodeFinished += HandleEpisodeFinished;
        }

        private void OnDestroy()
        {
            if (reward != null)
            {
                reward.EpisodeFinished -= HandleEpisodeFinished;
            }
        }

        private void HandleEpisodeFinished(
            TrialOutcome outcome,
            float episodeReward)
        {
            if (summary == null || summary.completed_trials >= targetTrials)
            {
                return;
            }

            summary.completed_trials++;
            summary.reward_sum += episodeReward;
            switch (outcome)
            {
                case TrialOutcome.Success:
                    summary.success++;
                    summary.success_crossing_time_sum +=
                        trialManager.ElapsedSeconds;
                    break;
                case TrialOutcome.Collision:
                    summary.collision++;
                    break;
                case TrialOutcome.Timeout:
                    summary.timeout++;
                    break;
                case TrialOutcome.Fall:
                    summary.fall++;
                    break;
                case TrialOutcome.OutOfBounds:
                    summary.out_of_bounds++;
                    break;
            }

            if (summary.completed_trials >= targetTrials)
            {
                StartCoroutine(WriteAndQuit());
            }
        }

        private IEnumerator WriteAndQuit()
        {
            yield return new WaitForEndOfFrame();
            summary.mean_reward = summary.completed_trials > 0
                ? summary.reward_sum / summary.completed_trials
                : 0f;
            summary.success_rate = summary.completed_trials > 0
                ? (float)summary.success / summary.completed_trials
                : 0f;
            summary.mean_success_crossing_time = summary.success > 0
                ? summary.success_crossing_time_sum / summary.success
                : 0f;

            string fullPath = Path.GetFullPath(outputPath);
            string directory = Path.GetDirectoryName(fullPath);
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

            File.WriteAllText(
                fullPath,
                JsonUtility.ToJson(summary, true));
            Debug.Log("Evaluation complete: " + fullPath);
            Application.Quit(0);
        }

        private static int ReadIntArgument(string prefix, int fallback)
        {
            string value = ReadStringArgument(prefix, null);
            return int.TryParse(value, out int result) ? result : fallback;
        }

        private static string ReadStringArgument(
            string prefix,
            string fallback)
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                if (arguments[i].StartsWith(
                    prefix,
                    StringComparison.OrdinalIgnoreCase))
                {
                    return arguments[i].Substring(prefix.Length).Trim('"');
                }
            }

            return fallback;
        }

        [Serializable]
        private sealed class EvaluationSummary
        {
            public string run_id;
            public int seed;
            public int target_trials;
            public int completed_trials;
            public int success;
            public int collision;
            public int timeout;
            public int fall;
            public int out_of_bounds;
            public float success_rate;
            public float mean_reward;
            public float mean_success_crossing_time;
            public float reward_sum;
            public float success_crossing_time_sum;
        }
    }
}
