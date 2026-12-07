using Unity.MLAgents.Actuators;
using UnityEngine;

namespace HumanCrossing.Training
{
    /// <summary>Visual targets only, in pedestrian-root metres; never drives physics or sensors.</summary>
    public sealed class PredictedHandPose : MonoBehaviour
    {
        public const float Scale = 2f;
        public static readonly Vector3 NeutralLeft = new Vector3(-.3f, 1.1f, .2f);
        public static readonly Vector3 NeutralRight = new Vector3(.3f, 1.1f, .2f);
        public Vector3 LeftLocal { get; private set; } = NeutralLeft;
        public Vector3 RightLocal { get; private set; } = NeutralRight;
        public bool HasPrediction { get; private set; }

        public void Apply(ActionSegment<float> actions)
        {
            if (!TryDecode(actions, 2, out Vector3 left) || !TryDecode(actions, 5, out Vector3 right))
            {
                ResetPose();
                return;
            }
            LeftLocal = left;
            RightLocal = right;
            HasPrediction = true;
        }

        public void ResetPose()
        {
            LeftLocal = NeutralLeft;
            RightLocal = NeutralRight;
            HasPrediction = false;
        }

        private static bool TryDecode(ActionSegment<float> actions, int start, out Vector3 metres)
        {
            metres = Vector3.zero;
            if (actions.Length < start + 3) return false;
            for (int i = 0; i < 3; i++)
            {
                float value = actions[start + i];
                if (float.IsNaN(value) || float.IsInfinity(value)) return false;
                metres[i] = Mathf.Clamp(value, -1f, 1f) * Scale;
            }
            return true;
        }
    }
}
