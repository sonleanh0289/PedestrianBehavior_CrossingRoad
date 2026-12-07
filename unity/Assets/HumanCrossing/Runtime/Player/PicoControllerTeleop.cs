using System.Collections.Generic;
using HumanCrossing.Training;
using HumanCrossing.Trials;
using Unity.MLAgents.Policies;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.XR;

namespace HumanCrossing.Player
{
    /// <summary>Tracked hands plus Y record one episode, X finish/save, A reset.</summary>
    [DefaultExecutionOrder(100)]
    [DisallowMultipleComponent]
    public sealed class PicoControllerTeleop : MonoBehaviour
    {
        [SerializeField, Range(10f, 180f)] private float bodyTurnDegreesPerSecond = 90f;
        [SerializeField, Range(.1f, .9f)] private float bodyTurnDeadZone = .25f;
        private PlayerController player;
        private PedestrianFirstPersonView view;
        private TrialManager trial;
        private PedestrianAgent agent;
        private ExpertDemonstrationCapture capture;
        private BehaviorParameters behaviour;
        private BehaviorType savedBehaviour;
        private bool manualRecording;
        private readonly PicoButtonEdges leftEdges = new PicoButtonEdges(), rightEdges = new PicoButtonEdges();
        private HandVisual leftHand, rightHand;
        private Material skinMaterial;
        private bool ownsMaterial;
        private GameObject visualRoot;
        private TextMesh statusText;
        private bool remoteView;
        private string message = "";
        private float messageUntil;

        public bool LeftTracked { get; private set; }
        public bool RightTracked { get; private set; }
        public Vector3 LeftPosition { get; private set; }
        public Vector3 RightPosition { get; private set; }
        public Quaternion LeftRotation { get; private set; } = Quaternion.identity;
        public Quaternion RightRotation { get; private set; } = Quaternion.identity;
        public bool ManualRecording { get { return manualRecording; } }
        public bool RemoteHandSource => remoteView;

        // Refresh the same world-space controller targets used by the avatar,
        // rather than recording a potentially previous-frame LateUpdate pose.
        public void RefreshHandsForLogging()
        {
            if (!isActiveAndEnabled) return;
            if (!remoteView && (view == null || !view.FirstPersonActive ||
                (trial != null && trial.IsRemoteReplica)))
            {
                SetHand(false, false, Vector3.zero, Quaternion.identity);
                SetHand(true, false, Vector3.zero, Quaternion.identity);
                return;
            }
            UpdateHands();
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void Register()
        {
            SceneManager.sceneLoaded -= Install;
            SceneManager.sceneLoaded += Install;
        }
        private static void Install(Scene scene, LoadSceneMode mode)
        {
            var players = new List<PlayerController>();
            foreach (GameObject root in scene.GetRootGameObjects())
                players.AddRange(root.GetComponentsInChildren<PlayerController>(false));
            if (players.Count == 1 && players[0].GetComponent<PicoControllerTeleop>() == null)
                players[0].gameObject.AddComponent<PicoControllerTeleop>();
        }
        private void Awake() { ResolveReferences(); }
        private void ResolveReferences()
        {
            player = GetComponent<PlayerController>(); view = GetComponent<PedestrianFirstPersonView>();
            agent = GetComponent<PedestrianAgent>(); capture = GetComponent<ExpertDemonstrationCapture>();
            behaviour = GetComponent<BehaviorParameters>();
            foreach (GameObject root in gameObject.scene.GetRootGameObjects())
            {
                TrialManager candidate = root.GetComponentInChildren<TrialManager>();
                if (candidate != null) { trial = candidate; break; }
            }
        }
        private void OnEnable()
        {
            remoteView = false; leftEdges.Reset(); rightEdges.Reset();
            SetHand(false, false, Vector3.zero, Quaternion.identity);
            SetHand(true, false, Vector3.zero, Quaternion.identity);
            Application.onBeforeRender += UpdateHands;
        }
        private void OnDisable()
        {
            Application.onBeforeRender -= UpdateHands;
            leftEdges.Reset(); rightEdges.Reset();
            SetHand(false, false, Vector3.zero, Quaternion.identity);
            SetHand(true, false, Vector3.zero, Quaternion.identity);
            if (statusText != null) statusText.gameObject.SetActive(false);
            RestoreBehaviour();
        }
        private void Update()
        {
            if (view == null || trial == null) ResolveReferences();
            if (manualRecording && capture != null && !capture.CaptureRequested && !capture.RecordingActive) RestoreBehaviour();
            if (remoteView || trial == null || trial.IsRemoteReplica || view == null || !view.FirstPersonActive)
            { leftEdges.Reset(); rightEdges.Reset(); return; }
            InputDevice left = InputDevices.GetDeviceAtXRNode(XRNode.LeftHand);
            InputDevice right = InputDevices.GetDeviceAtXRNode(XRNode.RightHand);
            left.TryGetFeatureValue(CommonUsages.primaryButton, out bool x);
            left.TryGetFeatureValue(CommonUsages.secondaryButton, out bool y);
            right.TryGetFeatureValue(CommonUsages.primaryButton, out bool a);
            PicoButtonPresses l = leftEdges.Sample(left.isValid, unchecked((uint)left.GetHashCode()), x, y);
            PicoButtonPresses r = rightEdges.Sample(right.isValid, unchecked((uint)right.GetHashCode()), a, false);
            HandleCommands(l.secondary, l.primary, r.primary);
            if (!r.primary && !view.RecenterPending && view.isActiveAndEnabled &&
                player != null && player.IndependentRoomScaleBodyFacing && trial.State == TrialState.Running &&
                right.isValid && right.TryGetFeatureValue(CommonUsages.primary2DAxis, out Vector2 axis))
            {
                player.TryRotateRoomScaleBody(PicoTrackingMath.ResolveBodyTurnDegrees(
                    axis.x, Time.unscaledDeltaTime, bodyTurnDeadZone, bodyTurnDegreesPerSecond));
            }
        }
        public void HandleCommands(bool startPressed, bool savePressed, bool resetPressed)
        {
            if (trial == null || trial.IsRemoteReplica) return;
            if (resetPressed)
            {
                int previousResetVersion = player.ResetVersion;
                if (view != null) view.RequestTrackingRecenter();
                if (capture != null && capture.enabled && agent != null && agent.enabled)
                    capture.RequestTrialReset(trial.Outcome);
                else if (agent != null && agent.enabled) agent.EpisodeInterrupted();
                // Do not rely solely on recorder/Agent event subscription to reset the scene.
                if (player.ResetVersion == previousResetVersion) trial.RequestReset();
                SetHand(false, false, Vector3.zero, Quaternion.identity);
                SetHand(true, false, Vector3.zero, Quaternion.identity);
                player.GetComponentInChildren<PedestrianAvatarRig>()?.ResetHandPose();
                Notify("SCENE RESET: new traffic/trial; look forward to align, hands neutral");
                return;
            }
            if (savePressed)
            {
                if (capture != null && capture.enabled)
                {
                    capture.RequestCaptureStopAfterCurrentTrial();
                    Notify(capture.RecordingActive ? "SAVE pending: finish the crossing" : "Recording stopped");
                }
                return;
            }
            if (!startPressed) return;
            if (capture == null || !capture.enabled || agent == null || !agent.enabled || behaviour == null)
            { Notify("Recorder / Agent unavailable"); return; }
            if (capture.CaptureRequested || capture.RecordingActive)
            { Notify(capture.SavePending ? "Finish trial before starting again" : "Already recording"); return; }
            savedBehaviour = behaviour.BehaviorType;
            behaviour.BehaviorType = BehaviorType.HeuristicOnly;
            manualRecording = true;
            if (!capture.RequestCaptureStart(true)) { RestoreBehaviour(); Notify(string.IsNullOrEmpty(capture.LastRejectionReason)?"Could not start recording":capture.LastRejectionReason); }
            else Notify("REC one episode: reach goal to auto-save, then press Y again");
        }
        private void RestoreBehaviour()
        {
            if (manualRecording && behaviour != null) behaviour.BehaviorType = savedBehaviour;
            manualRecording = false;
        }
        private void Notify(string text) { message = text; messageUntil = Time.unscaledTime + 3f; Debug.Log("[PICO controls] " + text); }
        private void LateUpdate() { UpdateHands(); UpdateStatus(); }
        private void UpdateHands()
        {
            if (!enabled || remoteView || view == null || !view.FirstPersonActive || (trial != null && trial.IsRemoteReplica)) return;
            ReadHand(false, XRNode.LeftHand); ReadHand(true, XRNode.RightHand);
        }
        private void ReadHand(bool right, XRNode node)
        {
            InputDevice device = InputDevices.GetDeviceAtXRNode(node);
            bool valid = device.isValid;
            if (device.TryGetFeatureValue(CommonUsages.isTracked, out bool tracked) && !tracked) valid = false;
            Vector3 position = Vector3.zero; Quaternion rotation = Quaternion.identity;
            valid = valid && device.TryGetFeatureValue(CommonUsages.devicePosition, out Vector3 rawPosition) &&
                device.TryGetFeatureValue(CommonUsages.deviceRotation, out Quaternion rawRotation) &&
                view.TryGetControllerWorldPose(rawPosition, rawRotation, out position, out rotation);
            SetHand(right, valid, position, rotation);
        }
        public void ApplyRemoteHands(bool leftTracked, Vector3 leftPosition, Quaternion leftRotation,
            bool rightTracked, Vector3 rightPosition, Quaternion rightRotation, float blend = 1f)
        {
            remoteView = true;
            SetHand(false, leftTracked, LeftTracked ? Vector3.Lerp(LeftPosition, leftPosition, blend) : leftPosition,
                LeftTracked ? Quaternion.Slerp(LeftRotation, leftRotation, blend) : leftRotation);
            SetHand(true, rightTracked, RightTracked ? Vector3.Lerp(RightPosition, rightPosition, blend) : rightPosition,
                RightTracked ? Quaternion.Slerp(RightRotation, rightRotation, blend) : rightRotation);
        }
        private void SetHand(bool right, bool valid, Vector3 position, Quaternion rotation)
        {
            valid &= PicoTrackingMath.Finite(position) && PicoTrackingMath.ValidRotation(rotation);
            HandVisual hand = right ? rightHand : leftHand;
            // The realistic avatar owns skinned arms and IK. Keep this legacy fallback
            // only for prototype scenes; never place procedural hands over the new rig.
            bool hasAvatar = player != null && player.GetComponentInChildren<PedestrianAvatarRig>(true) != null;
            if (valid && hand == null && !hasAvatar)
            {
                CreateVisualRoot();
                hand = new HandVisual(player, visualRoot.transform, skinMaterial, right);
                if (right) rightHand = hand; else leftHand = hand;
            }
            if (right) { RightTracked = valid; if (valid) { RightPosition = position; RightRotation = rotation; } }
            else { LeftTracked = valid; if (valid) { LeftPosition = position; LeftRotation = rotation; } }
            if (hand != null) hand.Apply(valid, position, rotation);
        }
        private void CreateVisualRoot()
        {
            if (visualRoot != null) return;
            visualRoot = new GameObject("VR Controller Hands"); visualRoot.transform.SetParent(transform, false);
            Renderer headRenderer = transform.Find("Humanoid/Head")?.GetComponent<Renderer>();
            skinMaterial = headRenderer != null ? headRenderer.sharedMaterial : null;
            if (skinMaterial == null)
            {
                skinMaterial = new Material(Shader.Find("Universal Render Pipeline/Unlit") ?? Shader.Find("Unlit/Color"));
                skinMaterial.color = new Color(0.8f, 0.55f, 0.4f); ownsMaterial = true;
            }
        }
        private void UpdateStatus()
        {
            if (remoteView || view == null || !view.FirstPersonActive || view.ViewCamera == null) return;
            if (statusText == null)
            {
                var label = new GameObject("VR Recording Status"); label.transform.SetParent(view.ViewCamera.transform, false);
                label.transform.localPosition = new Vector3(0f, -0.24f, 0.7f);
                statusText = label.AddComponent<TextMesh>();
                statusText.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
                statusText.fontSize = 48; statusText.characterSize = 0.012f;
                statusText.anchor = TextAnchor.MiddleCenter; statusText.alignment = TextAlignment.Center;
                label.GetComponent<MeshRenderer>().sharedMaterial = statusText.font.material;
            }
            string state = capture == null ? "NO RECORDER" : capture.WaitingForTracking ? "WAITING FOR TRACKING" : capture.SavePending ? "SAVE PENDING (finish trial)" : capture.RecordingActive ? "RECORDING" : "IDLE";
            statusText.gameObject.SetActive(true);
            statusText.color = capture != null && capture.RecordingActive ? (capture.SavePending ? Color.yellow : Color.green) : Color.white;
            statusText.text = "Y Record 1 | X Save | A Reset\n" + state +
                (capture != null ? " | Saved " + capture.AcceptedTrialCount + " / Rejected " + capture.RejectedTrialCount : "") +
                (capture != null && !string.IsNullOrEmpty(capture.LastRejectionReason)?"\n"+capture.LastRejectionReason:"")+
                (player != null && player.IndependentRoomScaleBodyFacing ? "\nRight stick: turn body" : "") +
                (Time.unscaledTime < messageUntil ? "\n" + message : "");
        }
        private void OnApplicationPause(bool paused)
        { if (paused) { leftEdges.Reset(); rightEdges.Reset(); } }
        private void OnDestroy()
        {
            if (leftHand != null) leftHand.Restore(); if (rightHand != null) rightHand.Restore();
            if (visualRoot != null) Destroy(visualRoot);
            if (statusText != null) Destroy(statusText.gameObject);
            if (ownsMaterial && skinMaterial != null) Destroy(skinMaterial);
        }

        private sealed class HandVisual
        {
            private readonly GameObject root;
            private readonly Transform palm, upperArm, forearm, shoulder;
            private readonly PlayerController player;
            private readonly bool right;
            private readonly Dictionary<Renderer, bool> originalRenderers = new Dictionary<Renderer, bool>();
            private bool hidden;
            public HandVisual(PlayerController player, Transform parent, Material material, bool right)
            {
                this.player = player; this.right = right;
                root = new GameObject(right ? "Right Tracked Hand" : "Left Tracked Hand"); root.transform.SetParent(parent, false);
                shoulder = player.transform.Find(right ? "Humanoid/Right Arm" : "Humanoid/Left Arm");
                if (shoulder != null)
                    foreach (Renderer renderer in shoulder.GetComponentsInChildren<Renderer>(true)) originalRenderers[renderer] = renderer.enabled;
                upperArm = Part(PrimitiveType.Capsule, "Upper Arm", root.transform, material);
                forearm = Part(PrimitiveType.Capsule, "Forearm", root.transform, material);
                palm = Part(PrimitiveType.Cube, "Palm", root.transform, material);
                palm.localScale = new Vector3(0.085f, 0.04f, 0.105f);
                // Separate wrist root avoids inheriting the palm mesh's nonuniform scale.
                var wrist = new GameObject("Wrist"); wrist.transform.SetParent(root.transform, false);
                palm.SetParent(wrist.transform, false);
                for (int i = 0; i < 4; i++)
                {
                    Transform finger = Part(PrimitiveType.Cube, "Finger " + i, wrist.transform, material);
                    finger.localPosition = new Vector3(-0.03f + i * 0.02f, -0.015f, 0.065f);
                    finger.localRotation = Quaternion.Euler(35f, 0f, 0f);
                    finger.localScale = new Vector3(0.017f, 0.025f, 0.065f);
                }
                Transform thumb = Part(PrimitiveType.Cube, "Thumb", wrist.transform, material);
                thumb.localPosition = new Vector3(right ? -0.05f : 0.05f, -0.01f, 0.015f);
                thumb.localRotation = Quaternion.Euler(20f, right ? -40f : 40f, 0f);
                thumb.localScale = new Vector3(0.024f, 0.025f, 0.065f);
            }
            private static Transform Part(PrimitiveType type, string name, Transform parent, Material material)
            {
                // Destroy the temporary primitive outside the avatar hierarchy;
                // keep its mesh only, so the tracked arms never add colliders.
                GameObject prototype = GameObject.CreatePrimitive(type); prototype.SetActive(false);
                Mesh mesh = prototype.GetComponent<MeshFilter>().sharedMesh;
                Object.Destroy(prototype);
                var part = new GameObject(name); part.transform.SetParent(parent, false);
                part.AddComponent<MeshFilter>().sharedMesh = mesh;
                part.AddComponent<MeshRenderer>().sharedMaterial = material;
                return part.transform;
            }
            public void Apply(bool valid, Vector3 position, Quaternion rotation)
            {
                root.SetActive(valid);
                if (!valid) { Restore(); return; }
                if (!hidden)
                {
                    foreach (var item in originalRenderers) if (item.Key != null) item.Key.enabled = false;
                    hidden = true;
                }
                palm.parent.SetPositionAndRotation(position, rotation);
                Vector3 start = shoulder != null ? shoulder.position : player.transform.position + Vector3.up * 1.3f;
                Vector3 elbow = PicoTrackingMath.ResolveElbow(start, position, player.FacingDirection, !right);
                Segment(upperArm, start, elbow, 0.055f); Segment(forearm, elbow, position, 0.045f);
            }
            private static void Segment(Transform segment, Vector3 a, Vector3 b, float radius)
            {
                Vector3 delta = b - a;
                segment.SetPositionAndRotation((a+b)*0.5f, delta.sqrMagnitude > 0.00001f ? Quaternion.FromToRotation(Vector3.up, delta.normalized) : Quaternion.identity);
                segment.localScale = new Vector3(radius * 2f, Mathf.Max(radius, delta.magnitude * 0.5f), radius * 2f);
            }
            public void Restore()
            {
                if (!hidden) return;
                foreach (var item in originalRenderers) if (item.Key != null) item.Key.enabled = item.Value;
                hidden = false;
            }
        }
    }
}
