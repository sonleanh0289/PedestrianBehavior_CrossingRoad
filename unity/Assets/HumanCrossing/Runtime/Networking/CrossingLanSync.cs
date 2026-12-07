using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using HumanCrossing.Logging;
using HumanCrossing.Player;
using HumanCrossing.Scenarios;
using HumanCrossing.Training;
using HumanCrossing.Trials;
using Unity.MLAgents;
using Unity.MLAgents.Demonstrations;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace HumanCrossing.Networking
{
    /// <summary>
    /// The headset owns simulation. The desktop is an opt-in spectator.
    /// No discovery broadcasts: explicit IP allowlist plus HMAC pairing.
    /// All socket reads are nonblocking and bounded per frame.
    /// </summary>
    [DefaultExecutionOrder(1000)]
    [DisallowMultipleComponent]
    public sealed class CrossingLanSync : MonoBehaviour
    {
        [Serializable] private sealed class Settings { public string desktopIp; public string pairingKeyBase64; }
        private const float LeaseSeconds = 3f;
        private const float SendInterval = 1f / 30f;
        private PlayerController player;
        private ScenarioManager scenario;
        private TrialManager trial;
        private CrossingRewardBase reward;
        private readonly Transform[] bones = new Transform[21];
        private PedestrianAvatarRig avatar;
        private Transform visualRoot;
        private Vector3 originalHipsPosition;
        private Transform head;
        private Vector3 originalHeadPosition, originalScale;
        private Quaternion originalHeadRotation;
        private readonly Dictionary<Behaviour, bool> savedBehaviours = new Dictionary<Behaviour, bool>();
        private readonly Dictionary<Collider, bool> savedColliders = new Dictionary<Collider, bool>();
        private readonly Dictionary<Renderer, bool> savedHeadRenderers = new Dictionary<Renderer, bool>();
        private Camera originalCamera, spectatorCamera;
        private AudioListener originalListener;
        private bool originalCameraEnabled, originalListenerEnabled;
        private string originalCameraTag;
        private UdpClient socket;
        private IPEndPoint peer;
        private IPAddress allowedDesktop, allowedHeadset;
        private byte[] pairingKey;
        private Guid client, session;
        private CrossingSequenceGate gate;
        private CrossingSequenceGate trafficGate;
        private CrossingTrafficSnapshot latestTraffic;
        private CrossingSnapshot latest;
        private float lastPeerAt = -100f, nextSendAt, nextHelloAt, nextResetAt;
        private long sendSequence, resetRequest, lastReset;
        private bool desktopActive, paused, sourcePositionValid, snapNext;
        private bool originalRunInBackground;
        private Vector3 previousSourcePosition;
        private float previousSourceAt;
        private int previousResetVersion = -1;
        private string previousTrialId;
        private string headsetIp = "";
        private string status = "Local mode. Wi-Fi sync is off.";

        public bool DesktopActive { get { return desktopActive; } }
        public bool IsConnected { get { return socket != null && peer != null && Time.realtimeSinceStartup - lastPeerAt < LeaseSeconds; } }
        public float RemoteReward { get { return latest != null ? latest.reward : 0f; } }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void Register()
        {
            SceneManager.sceneLoaded -= Install;
            SceneManager.sceneLoaded += Install;
        }
        private static void Install(Scene scene, LoadSceneMode mode)
        {
            var players = new List<PlayerController>();
            var trials = new List<TrialManager>();
            var scenarios = new List<ScenarioManager>();
            foreach (GameObject root in scene.GetRootGameObjects())
            {
                players.AddRange(root.GetComponentsInChildren<PlayerController>(false));
                trials.AddRange(root.GetComponentsInChildren<TrialManager>(false));
                scenarios.AddRange(root.GetComponentsInChildren<ScenarioManager>(false));
            }
            // Never install automatically in parallel training environments.
            if (players.Count != 1 || trials.Count != 1 || scenarios.Count != 1 ||
                players[0].GetComponent<CrossingLanSync>() != null) return;
            var bridge = players[0].gameObject.AddComponent<CrossingLanSync>();
            bridge.player = players[0]; bridge.trial = trials[0]; bridge.scenario = scenarios[0];
            bridge.Initialize();
        }
        private void Initialize()
        {
            session = Guid.NewGuid();
            avatar = player.GetComponentInChildren<PedestrianAvatarRig>(true);
            string[] paths = { "Humanoid", "Humanoid/Torso", "Humanoid/Left Arm", "Humanoid/Right Arm", "Humanoid/Left Leg", "Humanoid/Right Leg" };
            for (int i = 0; i < bones.Length; i++) bones[i] = avatar != null
                ? avatar.Bone(PedestrianAvatarRig.SyncedBones[i]) : i < paths.Length ? player.transform.Find(paths[i]) : null;
            visualRoot = avatar != null ? avatar.VisualRoot : bones[0];
            head = avatar != null ? avatar.Bone(HumanBodyBones.Head) : player.transform.Find("Humanoid/Head");
            if (avatar != null && bones[0] != null) originalHipsPosition = bones[0].localPosition;
            if (head != null) { originalHeadPosition = head.localPosition; originalHeadRotation = head.localRotation; }
            if (visualRoot != null) originalScale = visualRoot.localScale;
            foreach (GameObject root in gameObject.scene.GetRootGameObjects())
                foreach (CrossingRewardBase candidate in root.GetComponentsInChildren<CrossingRewardBase>())
                    if (candidate.enabled) reward = candidate;
            try
            {
                TextAsset file = Resources.Load<TextAsset>("CrossingLanSettings");
                if (file == null) throw new ArgumentException("Missing Resources/CrossingLanSettings.json");
                Settings settings = JsonUtility.FromJson<Settings>(file.text);
                if (!TryLanAddress(settings.desktopIp, out allowedDesktop)) throw new ArgumentException("Set a private IPv4 desktop address.");
                pairingKey = Convert.FromBase64String(settings.pairingKeyBase64);
                if (pairingKey.Length != 32) throw new ArgumentException("Pairing key must have 32 bytes.");
            }
            catch (Exception e) when (e is ArgumentException || e is FormatException)
            { status = "LAN sync settings: " + e.Message; Debug.LogWarning(status); return; }
            headsetIp = PlayerPrefs.GetString("CrossingLan.HeadsetIp", "");
            foreach (string arg in Environment.GetCommandLineArgs())
                if (arg.StartsWith("--crossingHeadsetIp=")) headsetIp = arg.Substring("--crossingHeadsetIp=".Length);
            if (Application.platform == RuntimePlatform.Android) OpenSource();
            else if (Array.Exists(Environment.GetCommandLineArgs(), a => a == "--crossing-sync=desktop")) StartDesktop();
        }

        public static bool TryLanAddress(string text, out IPAddress address)
        {
            if (!IPAddress.TryParse(text, out address) || address.AddressFamily != AddressFamily.InterNetwork) return false;
            byte[] b = address.GetAddressBytes();
            return b[0] == 10 || (b[0] == 172 && b[1] >= 16 && b[1] <= 31) || (b[0] == 192 && b[1] == 168);
        }
        public void StartDesktop()
        {
            if (desktopActive || Application.platform == RuntimePlatform.Android || player == null) return;
            if (pairingKey == null || pairingKey.Length != 32) { status = "Configure CrossingLanSettings.json first."; return; }
            if (!TryLanAddress(headsetIp.Trim(), out allowedHeadset)) { status = "Enter the headset's private Wi-Fi IPv4 address."; return; }
            foreach (GameObject root in gameObject.scene.GetRootGameObjects())
            {
                foreach (ExpertDemonstrationCapture capture in root.GetComponentsInChildren<ExpertDemonstrationCapture>())
                    if (capture.CaptureRequested || capture.RecordingActive || capture.AutomatedCollection)
                    { status = "Stop demo recording before switching to the PC spectator."; return; }
                foreach (EvaluationRunController evaluation in root.GetComponentsInChildren<EvaluationRunController>())
                    if (evaluation.EvaluationActive)
                    { status = "Do not enable spectator mode during model evaluation."; return; }
            }
            try { socket = OpenSocket(CrossingSyncProtocol.DesktopPort); }
            catch (SocketException e) { status = "Cannot start LAN sync: " + e.Message; Debug.LogWarning(status); return; }
            client = Guid.NewGuid(); gate = new CrossingSequenceGate(); trafficGate = new CrossingSequenceGate();
            latestTraffic = null; latest = null; peer = null;
            resetRequest = 0; lastPeerAt = -100f; nextHelloAt = 0f; previousTrialId = null;
            desktopActive = true;
            originalRunInBackground = Application.runInBackground;
            Application.runInBackground = true;
            PlayerPrefs.SetString("CrossingLan.HeadsetIp", headsetIp.Trim());
            trial.SetRemoteReplica(true); scenario.SetRemoteReplica(true); player.SetRemoteReplica(true);
            if (avatar != null) avatar.SetRemote(true);
            foreach (GameObject root in gameObject.scene.GetRootGameObjects())
                foreach (Behaviour behaviour in root.GetComponentsInChildren<Behaviour>(true))
                    if (behaviour is Agent || behaviour is DecisionRequester || behaviour is DemonstrationRecorder ||
                        behaviour is ExpertDemonstrationCapture || behaviour is EvaluationRunController ||
                        behaviour is CrossingRewardBase || behaviour is DataManager ||
                        behaviour is PedestrianVisualController || behaviour is PedestrianFirstPersonView || behaviour is PicoControllerTeleop)
                    {
                        savedBehaviours[behaviour] = behaviour.enabled;
                        behaviour.enabled = false;
                    }
            foreach (Collider collider in player.GetComponentsInChildren<Collider>(true))
            { savedColliders[collider] = collider.enabled; collider.enabled = false; }
            CreateSpectatorView();
            status = "Waiting for paired headset at " + allowedHeadset + "...";
        }
        public void StopDesktop()
        {
            if (!desktopActive) return;
            desktopActive = false; CloseSocket(); peer = null; latest = null;
            Application.runInBackground = originalRunInBackground;
            RestoreSpectatorView();
            // Keep replica guards up during OnEnable (ML-Agents may reset).
            foreach (var item in savedBehaviours) if (item.Key != null) item.Key.enabled = item.Value;
            foreach (var item in savedColliders) if (item.Key != null) item.Key.enabled = item.Value;
            savedBehaviours.Clear(); savedColliders.Clear();
            if (head != null) { head.localPosition = originalHeadPosition; head.localRotation = originalHeadRotation; }
            if (visualRoot != null) visualRoot.localScale = originalScale;
            if (avatar != null) { if (bones[0] != null) bones[0].localPosition = originalHipsPosition; avatar.SetRemote(false); }
            scenario.SetRemoteReplica(false); player.SetRemoteReplica(false); trial.SetRemoteReplica(false);
            trial.BeginNewTrial(); status = "Local mode. Wi-Fi sync is off.";
        }
        public void RequestHeadsetReset()
        {
            if (!desktopActive || !IsConnected || latest == null || resetRequest > latest.acknowledgedReset) return;
            resetRequest++; nextResetAt = 0f;
        }
        private void OpenSource()
        {
            try
            {
                socket = OpenSocket(CrossingSyncProtocol.HeadsetPort); sourcePositionValid = false;
                Debug.Log("[Crossing LAN] Headset authority; allowed PC " + allowedDesktop + ", UDP " + CrossingSyncProtocol.HeadsetPort);
            }
            catch (SocketException e) { status = e.Message; Debug.LogWarning("[Crossing LAN] " + status); }
        }
        private static UdpClient OpenSocket(int port)
        {
            var udp = new UdpClient(AddressFamily.InterNetwork);
            try
            {
                udp.Client.ExclusiveAddressUse = true;
                udp.Client.Bind(new IPEndPoint(IPAddress.Any, port));
                udp.Client.Blocking = false;
                return udp;
            }
            catch { udp.Dispose(); throw; }
        }
        private void Update()
        {
            if (socket == null || paused) return;
            float now = Time.realtimeSinceStartup;
            try
            {
                for (int i = 0; i < 64 && socket.Available > 0; i++)
                {
                    var endpoint = new IPEndPoint(IPAddress.Any, 0);
                    byte[] datagram = socket.Receive(ref endpoint);
                    // Check exact known address before authenticating or decoding.
                    if (desktopActive ? !endpoint.Address.Equals(allowedHeadset) : !endpoint.Address.Equals(allowedDesktop)) continue;
                    if (!CrossingDatagramSecurity.TryVerify(datagram, pairingKey, out byte[] bytes) ||
                        !CrossingSyncProtocol.TryDecode(bytes, out CrossingPacket packet)) continue;
                    if (desktopActive) ReceiveDesktop(packet, endpoint, now);
                    else ReceiveSource(packet, endpoint, now);
                }
                if (desktopActive)
                {
                    if (peer != null && now - lastPeerAt >= LeaseSeconds)
                    { peer = null; status = "Connection lost. Replica frozen; reconnecting..."; }
                    if (now >= nextHelloAt)
                    {
                        nextHelloAt = now + 0.5f;
                        Send(new CrossingPacket { kind = CrossingPacketKind.Hello, client = client },
                            new IPEndPoint(allowedHeadset, CrossingSyncProtocol.HeadsetPort));
                    }
                    if (IsConnected && latest != null && resetRequest > latest.acknowledgedReset && now >= nextResetAt)
                    {
                        nextResetAt = now + 0.2f;
                        Send(new CrossingPacket { kind = CrossingPacketKind.Reset, client = client,
                            session = session, sequence = resetRequest }, peer);
                    }
                }
                else if (peer != null && now - lastPeerAt >= LeaseSeconds) peer = null;
            }
            catch (SocketException e)
            {
                if (e.SocketErrorCode != SocketError.WouldBlock && e.SocketErrorCode != SocketError.ConnectionReset)
                    status = "LAN socket: " + e.SocketErrorCode;
            }
        }
        private void ReceiveSource(CrossingPacket packet, IPEndPoint endpoint, float now)
        {
            if (endpoint.Port != CrossingSyncProtocol.DesktopPort) return;
            bool paired = peer != null && peer.Equals(endpoint) && client == packet.client;
            if (packet.kind == CrossingPacketKind.Hello)
            {
                if (!paired && peer != null && now - lastPeerAt < LeaseSeconds) return;
                if (!paired)
                {
                    // Retain acknowledgements across a dropped lease/app pause.
                    if (client != packet.client) lastReset = 0;
                    client = packet.client; peer = endpoint;
                }
                lastPeerAt = now;
            }
            else if (paired && packet.kind == CrossingPacketKind.Reset && packet.session == session && packet.sequence > lastReset)
            {
                var capture = player.GetComponent<ExpertDemonstrationCapture>();
                var agent = player.GetComponent<PedestrianAgent>();
                if (capture != null && capture.enabled && agent != null && agent.enabled)
                    capture.RequestTrialReset(trial.Outcome);
                else trial.RequestReset();
                lastReset = packet.sequence;
            }
        }
        private void ReceiveDesktop(CrossingPacket packet, IPEndPoint endpoint, float now)
        {
            if ((packet.kind != CrossingPacketKind.Snapshot && packet.kind != CrossingPacketKind.Traffic) || packet.client != client ||
                endpoint.Port != CrossingSyncProtocol.HeadsetPort || (peer != null && !peer.Equals(endpoint))) return;
            if (packet.kind == CrossingPacketKind.Traffic)
            {
                // Separate bounded datagram: do not fragment the avatar snapshot.
                // Ignore a reordered packet from another session/trial.
                if (latest == null || packet.session != session || packet.traffic.trialId != latest.context.trialId ||
                    !trafficGate.Accept(packet.session, packet.sequence)) return;
                latestTraffic = packet.traffic;
                return;
            }
            if (packet.snapshot.humanoidRig != (avatar != null))
            { status = "Avatar mismatch: rebuild PC and PICO from the same upgraded scene."; return; }
            if (!gate.Accept(packet.session, packet.sequence)) return;
            if (latest == null || session != packet.session || latest.context.trialId != packet.snapshot.context.trialId)
                latestTraffic = null;
            if (session != packet.session) resetRequest = packet.snapshot.acknowledgedReset;
            session = packet.session; peer = endpoint; lastPeerAt = now; latest = packet.snapshot;
            snapNext |= previousTrialId != latest.context.trialId || previousResetVersion != latest.resetVersion;
            previousTrialId = latest.context.trialId; previousResetVersion = latest.resetVersion;
            trial.ApplyRemoteState(latest.state, latest.outcome, latest.context, latest.elapsed);
            status = "Connected: " + endpoint.Address + " | 30 Hz | headset authority";
        }
        private void LateUpdate()
        {
            if (socket == null || paused) return;
            if (desktopActive)
            { if (latest != null && IsConnected) ApplyReplica(); return; }
            float now = Time.realtimeSinceStartup;
            if (peer == null || now - lastPeerAt >= LeaseSeconds || now < nextSendAt || trial.CurrentContext == null) return;
            nextSendAt = Mathf.Max(nextSendAt + SendInterval, now);
            var snapshot = Capture(now); snapshot.acknowledgedReset = lastReset;
            Send(new CrossingPacket { kind = CrossingPacketKind.Snapshot, client = client,
                session = session, sequence = ++sendSequence, snapshot = snapshot }, peer);
            Send(new CrossingPacket { kind = CrossingPacketKind.Traffic, client = client,
                session = session, sequence = sendSequence, traffic = new CrossingTrafficSnapshot {
                    trialId = trial.CurrentContext.trialId,
                    focusIndex = scenario.ActiveVehicle != null ? scenario.ActiveVehicleIndex : 0,
                    vehicles = scenario.CaptureTraffic()
                } }, peer);
        }
        private CrossingSnapshot Capture(float now)
        {
            Vector3 position = player.transform.position;
            Vector3 velocity = sourcePositionValid && previousResetVersion == player.ResetVersion && now > previousSourceAt
                ? (position - previousSourcePosition) / (now - previousSourceAt) : Vector3.zero;
            previousSourcePosition = position; previousSourceAt = now; previousResetVersion = player.ResetVersion; sourcePositionValid = true;
            var s = new CrossingSnapshot
            {
                context = trial.CurrentContext, state = trial.State, outcome = trial.Outcome,
                elapsed = trial.ElapsedSeconds, reward = reward != null ? reward.CurrentEpisodeReward : 0f,
                resetVersion = player.ResetVersion, position = position, rotation = player.transform.rotation,
                velocity = velocity, desiredVelocity = player.DesiredPlanarVelocity, command = player.CurrentVelocityCommand,
                facing = player.FacingDirection, running = player.IsRunning, backward = player.IsMovingBackward, action = player.CurrentAction,
                headPosition = head != null ? head.position : position + Vector3.up * 1.62f,
                headRotation = head != null ? head.rotation : Quaternion.identity,
                visualScale = visualRoot != null ? visualRoot.localScale : Vector3.one,
                visualRotation = visualRoot != null ? visualRoot.localRotation : Quaternion.identity,
                humanoidRig = avatar != null,
                hipsLocalPosition = avatar != null && bones[0] != null ? bones[0].localPosition : Vector3.zero,
                hasVehicle = scenario.ActiveVehicle != null, vehicleIndex = scenario.ActiveVehicleIndex, vehicleSample = scenario.ActiveSample
            };
            var view = player.GetComponent<PedestrianFirstPersonView>(); Camera camera = Camera.main;
            if (view != null && view.FirstPersonActive && camera != null)
            { s.headPosition = camera.transform.position; s.headRotation = camera.transform.rotation; }
            var hands = player.GetComponent<PicoControllerTeleop>();
            if (hands != null)
            {
                s.leftHandTracked = hands.LeftTracked; s.leftHandPosition = hands.LeftPosition; s.leftHandRotation = hands.LeftRotation;
                s.rightHandTracked = hands.RightTracked; s.rightHandPosition = hands.RightPosition; s.rightHandRotation = hands.RightRotation;
            }
            var capture = player.GetComponent<ExpertDemonstrationCapture>();
            if (capture != null)
            {
                s.demoCaptureRequested = capture.CaptureRequested; s.demoRecording = capture.RecordingActive;
                s.acceptedDemos = capture.AcceptedTrialCount; s.rejectedDemos = capture.RejectedTrialCount;
            }
            for (int i = 0; i < bones.Length; i++) s.bones[i] = bones[i] != null ? bones[i].localRotation : Quaternion.identity;
            if (s.hasVehicle)
            {
                var v = scenario.ActiveVehicle;
                s.vehiclePosition = v.transform.position; s.vehicleRotation = v.transform.rotation;
                s.vehicleSpeed = v.SpeedMps; s.vehicleTargetSpeed = v.TargetSpeedMps; s.vehicleAcceleration = v.CurrentAccelerationMps2;
                s.vehicleMotion = v.MotionState; s.conflict = v.ConflictPredicted;
            }
            return s;
        }
        private void ApplyReplica()
        {
            float blend = snapNext ? 1f : 1f - Mathf.Exp(-25f * Time.unscaledDeltaTime);
            var s = latest;
            player.ApplyRemoteState(Vector3.Lerp(player.transform.position, s.position, blend),
                Quaternion.Slerp(player.transform.rotation, s.rotation, blend), s.velocity, s.command,
                s.desiredVelocity, s.facing, s.running, s.backward, s.action, s.resetVersion);
            if (visualRoot != null) { visualRoot.localScale = s.visualScale; visualRoot.localRotation = Quaternion.Slerp(visualRoot.localRotation, s.visualRotation, blend); }
            if (avatar != null && s.humanoidRig && bones[0] != null)
                bones[0].localPosition = Vector3.Lerp(bones[0].localPosition, s.hipsLocalPosition, blend);
            for (int i = 0; i < bones.Length; i++)
                if (bones[i] != null) bones[i].localRotation = Quaternion.Slerp(bones[i].localRotation, s.bones[i], blend);
            if (head != null && avatar == null)
                head.SetPositionAndRotation(Vector3.Lerp(head.position, s.headPosition, blend), Quaternion.Slerp(head.rotation, s.headRotation, blend));
            player.GetComponent<PicoControllerTeleop>()?.ApplyRemoteHands(s.leftHandTracked, s.leftHandPosition, s.leftHandRotation,
                s.rightHandTracked, s.rightHandPosition, s.rightHandRotation, blend);
            if (latestTraffic != null && latestTraffic.trialId == s.context.trialId)
                scenario.ApplyRemoteVehicles(s.context.trialId, latestTraffic.focusIndex, latestTraffic.vehicles, blend);
            else
            {
            var active = scenario.ActiveVehicle;
            bool sameVehicle = !snapNext && active != null && scenario.ActiveVehicleIndex == s.vehicleIndex && active.Archetype == s.vehicleSample.vehicleArchetype;
            scenario.ApplyRemoteVehicle(s.context.trialId, s.hasVehicle, s.vehicleIndex, s.vehicleSample,
                sameVehicle ? Vector3.Lerp(active.transform.position, s.vehiclePosition, blend) : s.vehiclePosition,
                sameVehicle ? Quaternion.Slerp(active.transform.rotation, s.vehicleRotation, blend) : s.vehicleRotation,
                s.vehicleSpeed, s.vehicleTargetSpeed, s.vehicleAcceleration, s.vehicleMotion, s.conflict);
            }
            snapNext = false;
        }
        private void Send(CrossingPacket packet, IPEndPoint endpoint)
        {
            try
            {
                byte[] bytes = CrossingDatagramSecurity.Sign(CrossingSyncProtocol.Encode(packet), pairingKey);
                socket.Send(bytes, bytes.Length, endpoint);
            }
            catch (SocketException e) { status = "LAN send: " + e.SocketErrorCode; }
            catch (System.IO.InvalidDataException e) { status = "LAN snapshot: " + e.Message; }
        }
        private void CloseSocket() { if (socket != null) socket.Dispose(); socket = null; }
        private void CreateSpectatorView()
        {
            originalCamera = Camera.main;
            if (originalCamera == null) return;
            originalCameraEnabled = originalCamera.enabled;
            originalCameraTag = originalCamera.tag;
            originalListener = originalCamera.GetComponent<AudioListener>();
            if (originalListener != null) { originalListenerEnabled = originalListener.enabled; originalListener.enabled = false; }
            var cameraObject = new GameObject("LAN Spectator Camera");
            SceneManager.MoveGameObjectToScene(cameraObject, gameObject.scene);
            spectatorCamera = cameraObject.AddComponent<Camera>();
            spectatorCamera.CopyFrom(originalCamera);
            spectatorCamera.stereoTargetEye = StereoTargetEyeMask.None;
            spectatorCamera.ResetProjectionMatrix();
            cameraObject.tag = "MainCamera";
            originalCamera.tag = "Untagged";
            originalCamera.enabled = false;
            var view = player.GetComponent<PedestrianFirstPersonView>();
            if (view != null && view.FirstPersonActive)
            {
                spectatorCamera.transform.position = new Vector3(4f, 16f, -18f);
                spectatorCamera.transform.LookAt(Vector3.zero);
                spectatorCamera.fieldOfView = 52f;
            }
            else spectatorCamera.transform.SetPositionAndRotation(originalCamera.transform.position, originalCamera.transform.rotation);
            spectatorCamera.enabled = true;
            cameraObject.AddComponent<AudioListener>();
            if (head != null)
                foreach (Renderer renderer in head.GetComponentsInChildren<Renderer>(true))
                { savedHeadRenderers[renderer] = renderer.enabled; renderer.enabled = true; }
            if (avatar != null)
                foreach (Renderer renderer in avatar.HeadRenderers)
                    if (renderer != null) { savedHeadRenderers[renderer] = renderer.enabled; renderer.enabled = true; }
        }
        private void RestoreSpectatorView()
        {
            if (spectatorCamera != null) { spectatorCamera.enabled = false; Destroy(spectatorCamera.gameObject); spectatorCamera = null; }
            if (originalCamera != null) { originalCamera.tag = originalCameraTag; originalCamera.enabled = originalCameraEnabled; originalCamera = null; }
            if (originalListener != null) { originalListener.enabled = originalListenerEnabled; originalListener = null; }
            foreach (var item in savedHeadRenderers) if (item.Key != null) item.Key.enabled = item.Value;
            savedHeadRenderers.Clear();
        }
        private void OnEnable()
        {
            if (player == null || pairingKey == null || socket != null) return;
            if (Application.platform == RuntimePlatform.Android) OpenSource();
            else if (desktopActive)
            {
                try { socket = OpenSocket(CrossingSyncProtocol.DesktopPort); peer = null; nextHelloAt = 0f; }
                catch (SocketException e) { status = "LAN socket: " + e.Message; }
            }
        }
        private void OnDisable() { CloseSocket(); }
        private void OnDestroy() { CloseSocket(); RestoreSpectatorView(); }
        private void OnApplicationPause(bool value)
        {
            paused = value;
            if (Application.platform != RuntimePlatform.Android || player == null || pairingKey == null) return;
            CloseSocket(); peer = null;
            if (!value) OpenSource();
        }
        private void OnGUI()
        {
            if (Application.platform == RuntimePlatform.Android || player == null) return;
            GUILayout.BeginArea(new Rect(Mathf.Max(18f, Screen.width - 390f), Screen.width < 840 ? 475f : 18f, 372f, 250f), GUI.skin.box);
            GUILayout.Label("PICO / PC WI-FI SYNC"); GUILayout.Label(status);
            if (!desktopActive)
            {
                GUILayout.Label("Allowed PC: " + allowedDesktop);
                GUILayout.Label("Headset Wi-Fi IPv4:"); headsetIp = GUILayout.TextField(headsetIp, 45);
                if (GUILayout.Button("Connect PICO over Wi-Fi")) StartDesktop();
            }
            else
            {
                GUILayout.Label("Trial: " + (latest != null ? latest.context.trialId : "waiting"));
                GUILayout.Label("Outcome: " + trial.Outcome + " | t=" + trial.ElapsedSeconds.ToString("0.00") + "s");
                GUILayout.Label("Reward (headset): " + RemoteReward.ToString("0.000"));
                if (latest != null)
                    GUILayout.Label("Demo: " + (latest.demoRecording ? (latest.demoCaptureRequested ? "RECORDING" : "SAVE PENDING") : "IDLE") +
                        " | Saved " + latest.acceptedDemos + " / Rejected " + latest.rejectedDemos);
                GUI.enabled = IsConnected && latest != null;
                if (GUILayout.Button("Reset trial on headset")) RequestHeadsetReset();
                GUI.enabled = true;
                if (GUILayout.Button("Disconnect / local simulation")) StopDesktop();
            }
            GUILayout.EndArea();
        }
    }
}
