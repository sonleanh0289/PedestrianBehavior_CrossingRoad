using System;
using System.Collections;
using System.IO;
using HumanCrossing.Input;
using HumanCrossing.Trials;
using HumanCrossing.Logging;
using HumanCrossing.Utils;
using Unity.MLAgents.Demonstrations;
using UnityEngine;
using UnityEngine.InputSystem;

namespace HumanCrossing.Training
{
    [RequireComponent(typeof(PedestrianAgent))]
    [RequireComponent(typeof(DemonstrationRecorder))]
    public sealed class ExpertDemonstrationCapture : MonoBehaviour
    {
        [SerializeField] private PedestrianAgent agent;
        [SerializeField] private DemonstrationRecorder recorder;
        [SerializeField] private CrossingRewardBase reward;
        [SerializeField, Min(1)] private int targetSuccessfulTrials = 100;
        [Tooltip("Optional new dataset folder; empty preserves existing demonstration storage.")]
        [SerializeField] private string collectionSet = "";
        [Tooltip("V7 VR only: wait for controller tracking after reset; reject a demo if any recorded hand target is invalid.")]
        [SerializeField] private bool requireTrackedHandActions;
        private Coroutine trackingWarmup;
        private int handSampleCount, invalidHandSampleCount;
        private string recordingRawDirectory;
        public bool RequiresTrackedHandActions => requireTrackedHandActions;
        public bool WaitingForTracking => requireTrackedHandActions && captureRequested && !recordingActive;
        public string LastRejectionReason { get; private set; } = "";
        private DemoRawLink currentRawLink;
        private DataManager rawData;

        private TrialOutcome pendingOutcome = TrialOutcome.None;
        private string currentDemoPath;
        private string demonstrationDirectory;
        private bool captureRequested;
        private bool recordingActive;
        private bool automatedCollection;
        private bool automatedQuitScheduled;
        private int automatedTrialsRequested;
        private int fileSequence;
        private float originalTimeScale;

        public bool CaptureRequested { get { return captureRequested; } }
        public bool RecordingActive { get { return recordingActive; } }
        public int AcceptedTrialCount { get; private set; }
        public int RejectedTrialCount { get; private set; }
        public int TargetTrialCount { get { return targetSuccessfulTrials; } }
        public int TargetSuccessfulTrials { get { return targetSuccessfulTrials; } }
        public string DemonstrationDirectory { get { return demonstrationDirectory; } }
        public bool AutomatedCollection { get { return automatedCollection; } }
        public string LastSavedDemoPath { get; private set; }
        public bool SavePending { get { return recordingActive && !captureRequested; } }

        private void Awake()
        {
            ResolveReferences();
            demonstrationDirectory = CollectionSetPath.Append(ResolveDemonstrationDirectory(), collectionSet);
            Directory.CreateDirectory(demonstrationDirectory);
            AcceptedTrialCount = Directory.GetFiles(
                demonstrationDirectory,
                "*.demo",
                SearchOption.TopDirectoryOnly).Length;
            automatedTrialsRequested = ReadPositiveIntArgument(
                "--collectExpertTrials=");
            automatedCollection = automatedTrialsRequested > 0;
            if (automatedCollection)
            {
                targetSuccessfulTrials =
                    AcceptedTrialCount + automatedTrialsRequested;
            }

            recorder.Record = false;
            recorder.NumStepsToRecord = 0;
            recorder.DemonstrationDirectory = demonstrationDirectory;
        }

        private IEnumerator Start()
        {
            if (!automatedCollection)
            {
                yield break;
            }

            originalTimeScale = Time.timeScale;
            Time.timeScale = ReadFloatArgument(
                "--collectorTimeScale=",
                20f,
                1f,
                50f);
            yield return null;
            RequestCaptureStart();
        }

        private void OnEnable()
        {
            ResolveReferences();
            if (rawData != null) rawData.TrialLogStarted += HandleRawTrialStarted;
            if (agent != null)
            {
                agent.EpisodeBeginning += HandleAgentEpisodeBeginning;
                agent.DecisionSampled += HandleDecisionSample;
            }

            if (reward != null)
            {
                reward.EpisodeFinished += HandleEpisodeFinished;
            }
        }

        private void OnDisable()
        {
            if (rawData != null) rawData.TrialLogStarted -= HandleRawTrialStarted;
            if (agent != null)
            {
                agent.EpisodeBeginning -= HandleAgentEpisodeBeginning;
                agent.DecisionSampled -= HandleDecisionSample;
            }

            if (reward != null)
            {
                reward.EpisodeFinished -= HandleEpisodeFinished;
            }

            if(trackingWarmup!=null){StopCoroutine(trackingWarmup);trackingWarmup=null;}
            DiscardIncompleteRecording();
            if (automatedCollection && originalTimeScale > 0f)
            {
                Time.timeScale = originalTimeScale;
            }
        }

        private void Update()
        {
            Keyboard keyboard = Keyboard.current;
            bool keyboardToggle =
                keyboard != null && keyboard.f9Key.wasPressedThisFrame;
            bool joystickToggle =
                JoystickButtonUtility.WasPressedThisFrame(
                    JoystickLocomotionInput.RecordButtonNumber);
            if (!keyboardToggle && !joystickToggle)
            {
                return;
            }

            if (captureRequested || recordingActive)
            {
                // Finish and classify the current trial before stopping.
                RequestCaptureStopAfterCurrentTrial();
                return;
            }

            RequestCaptureStart();
        }

        public void Configure(
            PedestrianAgent newAgent,
            DemonstrationRecorder newRecorder,
            CrossingRewardBase newReward,
            int newTargetSuccessfulTrials = 100)
        {
            agent = newAgent;
            recorder = newRecorder;
            reward = newReward;
            targetSuccessfulTrials = Mathf.Max(1, newTargetSuccessfulTrials);
        }

        public bool RequestCaptureStart(bool allowAdditionalSession = false)
        {
            if (captureRequested || recordingActive)
            {
                return false;
            }
            if(requireTrackedHandActions && (agent==null||!agent.RecordsTrackedHandActions||!agent.TryReadTrackedHandActions(out _,out _)))
            {
                LastRejectionReason="Both controllers must be tracked before Y starts a V7 demo";
                return false;
            }
            if (AcceptedTrialCount >= targetSuccessfulTrials)
            {
                if (!allowAdditionalSession) return false;
                targetSuccessfulTrials = AcceptedTrialCount + 100;
            }

            LastRejectionReason="";
            captureRequested = true;
            // Force a clean episode boundary so no partial trial enters a demo.
            agent.EpisodeInterrupted();
            return true;
        }

        public void RequestCaptureStopAfterCurrentTrial()
        {
            captureRequested = false;
        }

        public void RequestTrialReset(TrialOutcome completedOutcome = TrialOutcome.None)
        {
            if(requireTrackedHandActions&&!recordingActive&&!automatedCollection)captureRequested=false;
            // EpisodeInterrupted writes the terminal flag before closing the
            // old writer. An unfinished trial is rejected, not marked Success.
            pendingOutcome = completedOutcome;
            agent.EpisodeInterrupted();
        }

        private void HandleEpisodeFinished(
            TrialOutcome outcome,
            float episodeReward)
        {
            pendingOutcome = outcome;
        }

        private void HandleAgentEpisodeBeginning()
        {
            if (recordingActive)
            {
                FinalizeRecording(pendingOutcome);
                // A manual start authorizes exactly one episode, including an
                // interrupted/failed one. Only the scripted collector batches
                // trials without another explicit press of the record button.
                if (!automatedCollection)
                {
                    captureRequested = false;
                }
            }

            pendingOutcome = TrialOutcome.None;
            if (AcceptedTrialCount >= targetSuccessfulTrials)
            {
                captureRequested = false;
                if (automatedCollection && !automatedQuitScheduled)
                {
                    automatedQuitScheduled = true;
                    StartCoroutine(QuitAutomatedCollector());
                }
            }

            if (captureRequested)
            {
                if(requireTrackedHandActions)
                {
                    if(trackingWarmup==null)trackingWarmup=StartCoroutine(BeginWhenTrackingReady());
                }
                else BeginRecording();
            }
        }

        private IEnumerator BeginWhenTrackingReady()
        {
            // EpisodeBeginning precedes the new raw trial and XR recenter. Never
            // write fake neutral-hand rows while waiting for those to settle.
            yield return null;
            float deadline=Time.unscaledTime+10f;
            while(captureRequested&&!recordingActive&&Time.unscaledTime<deadline)
            {
                if(rawData!=null&&rawData.IsRecording&&agent.TryReadTrackedHandActions(out _,out _))
                {
                    BeginRecording();HandleRawTrialStarted();break;
                }
                yield return null;
            }
            if(captureRequested&&!recordingActive)
            {captureRequested=false;LastRejectionReason="Tracking did not recover after reset; no demo was opened";}
            trackingWarmup=null;
        }

        private void HandleDecisionSample(PedestrianDecisionSample sample)
        {
            if(!recordingActive||!requireTrackedHandActions)return;
            handSampleCount++;
            if(!agent.LastHandTargetsTracked)invalidHandSampleCount++;
        }

        private void BeginRecording()
        {
            handSampleCount=invalidHandSampleCount=0;recordingRawDirectory=null;
            Directory.CreateDirectory(demonstrationDirectory);
            // Agent.EpisodeBeginning happens BEFORE TrialManager.RequestReset.
            // Bind only when the NEW raw trial starts, never to the previous trial.
            currentRawLink = null;
            string name;
            do
            {
                name = automatedCollection
                    ? "scripted" + fileSequence.ToString("D5")
                    : "exp" + DateTime.UtcNow.ToString("HHmmss") +
                      fileSequence.ToString("D5");
                fileSequence++;
                currentDemoPath = Path.Combine(
                    demonstrationDirectory,
                    name + ".demo");
            }
            while (File.Exists(currentDemoPath) || File.Exists(currentDemoPath + ".json"));

            recorder.DemonstrationDirectory = demonstrationDirectory;
            recorder.DemonstrationName = name;
            recorder.NumStepsToRecord = 0;
            recorder.Record = true;
            recordingActive = true;
        }

        private void FinalizeRecording(TrialOutcome outcome)
        {
            recorder.Record = false;
            recorder.Close();
            recordingActive = false;
            bool handQualityOk=!requireTrackedHandActions||(handSampleCount>0&&invalidHandSampleCount==0);
            if(requireTrackedHandActions&&!handQualityOk)
                LastRejectionReason="Demo rejected: controller tracking missing/out of range in "+invalidHandSampleCount+" / "+handSampleCount+" decisions";
            if(requireTrackedHandActions&&!string.IsNullOrEmpty(recordingRawDirectory))
                File.WriteAllText(Path.Combine(recordingRawDirectory,"demo_hand_quality.json"),JsonUtility.ToJson(new HandQuality {
                    hand_action_contract="tracked_local_xyz_div2_v7",samples=handSampleCount,
                    invalid_samples=invalidHandSampleCount,passed=handQualityOk},true));

            if (outcome == TrialOutcome.Success && handQualityOk && !string.IsNullOrEmpty(currentDemoPath) &&
                File.Exists(currentDemoPath) && new FileInfo(currentDemoPath).Length > 0)
            {
                AcceptedTrialCount++;
                LastSavedDemoPath = currentDemoPath;
                if (currentRawLink != null)
                {
                    currentRawLink.demo_file = Path.GetFileName(currentDemoPath);
                    using (var link = new StreamWriter(new FileStream(currentDemoPath + ".json", FileMode.CreateNew)))
                        link.Write(JsonUtility.ToJson(currentRawLink, true));
                }
            }
            else
            {
                RejectedTrialCount++;
                DeleteCurrentDemo();
            }

            currentDemoPath = null;
            currentRawLink = null;
        }

        [Serializable] private sealed class DemoRawLink
        {
            public int schema_version;
            public int observation_size;
            public int action_size;
            public string observation_schema;
            public string hand_action_contract, hand_quality_file;
            public string demo_file, trial_id, raw_collection_set, raw_trial_relative_path, hand_pose_file;
        }
        [Serializable] private sealed class HandQuality
        {public string hand_action_contract;public int samples,invalid_samples;public bool passed;}

        private void HandleRawTrialStarted()
        {
            if (!recordingActive || rawData == null) return;
            recordingRawDirectory=rawData.CurrentTrialDirectory;
            var trial = FindAnyObjectByType<TrialManager>();
            currentRawLink = new DemoRawLink {
                schema_version = 1, trial_id = trial != null ? trial.CurrentContext.trialId : "",
                observation_size = agent != null ? agent.InputObservationSize : PedestrianAgent.ObservationSize,
                action_size = agent != null ? agent.InputActionCount : PedestrianAgent.ContinuousActionCount,
                observation_schema = agent != null ? agent.ObservationSchemaId : "legacy25_v1",
                hand_action_contract = requireTrackedHandActions ? "tracked_local_xyz_div2_v7" : "",
                hand_quality_file = requireTrackedHandActions ? "demo_hand_quality.json" : "",
                raw_collection_set = rawData.CollectionSet,
                raw_trial_relative_path = Path.GetRelativePath(rawData.DataRoot, rawData.CurrentTrialDirectory).Replace('\\', '/'),
                hand_pose_file = "hand_pose.csv"
            };
        }

        private IEnumerator QuitAutomatedCollector()
        {
            yield return new WaitForEndOfFrame();
            Debug.Log(
                "SCRIPTED_EXPERT_COLLECTION_SUCCESS accepted=" +
                automatedTrialsRequested +
                " total_demos=" + AcceptedTrialCount +
                " rejected=" + RejectedTrialCount);
            Application.Quit(0);
        }

        private void DiscardIncompleteRecording()
        {
            if (!recordingActive || recorder == null)
            {
                return;
            }

            recorder.Record = false;
            recorder.Close();
            recordingActive = false;
            DeleteCurrentDemo();
            currentDemoPath = null;
        }

        private void DeleteCurrentDemo()
        {
            if (!string.IsNullOrEmpty(currentDemoPath) &&
                File.Exists(currentDemoPath))
            {
                File.Delete(currentDemoPath);
            }
        }

        private void ResolveReferences()
        {
            if (rawData == null) rawData = FindAnyObjectByType<DataManager>();
            if (agent == null)
            {
                agent = GetComponent<PedestrianAgent>();
            }

            if (recorder == null)
            {
                recorder = GetComponent<DemonstrationRecorder>();
            }

            if (reward == null)
            {
                reward = FindAnyObjectByType<CrossingRewardBase>();
            }
        }

        private static string ResolveDemonstrationDirectory()
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                const string prefix = "--demoRoot=";
                if (!arguments[i].StartsWith(
                    prefix,
                    StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string candidate = arguments[i].Substring(prefix.Length).Trim('"');
                return Path.GetFullPath(candidate);
            }

            return GetDefaultDemonstrationDirectory(Application.platform, Application.dataPath, Application.persistentDataPath);
        }

        public static string GetDefaultDemonstrationDirectory(RuntimePlatform platform, string dataPath, string persistentDataPath)
        {
            if (platform == RuntimePlatform.Android)
                return Path.Combine(persistentDataPath, "TrainingData", "Demonstrations", "continuous");
            string projectRoot = Path.GetFullPath(
                Path.Combine(dataPath, ".."));
            return Path.Combine(
                projectRoot,
                "TrainingData",
                "Demonstrations",
                "continuous");
        }

        private static int ReadPositiveIntArgument(string prefix)
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                if (!arguments[i].StartsWith(
                    prefix,
                    StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string value = arguments[i].Substring(prefix.Length);
                return int.TryParse(value, out int parsed)
                    ? Mathf.Max(0, parsed)
                    : 0;
            }

            return 0;
        }

        private static float ReadFloatArgument(
            string prefix,
            float fallback,
            float minimum,
            float maximum)
        {
            string[] arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                if (!arguments[i].StartsWith(
                    prefix,
                    StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string value = arguments[i].Substring(prefix.Length);
                return float.TryParse(value, out float parsed)
                    ? Mathf.Clamp(parsed, minimum, maximum)
                    : fallback;
            }

            return fallback;
        }
    }
}
