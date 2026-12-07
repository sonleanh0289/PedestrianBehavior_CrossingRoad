using Unity.MLAgents.Policies;
using UnityEngine;

namespace HumanCrossing.Training
{
    [DefaultExecutionOrder(-9000)]
    public sealed class V5InferenceGuard : MonoBehaviour
    {
        private void Awake()
        {
            var agent = GetComponent<PedestrianAgent>();
            var behavior = GetComponent<BehaviorParameters>();
            if (behavior.Model == null)
            {
                agent.enabled = false;
                Debug.LogWarning("Test: assign the " + behavior.BehaviorName + " ONNX model to Pedestrian > Behavior Parameters.", this);
                return;
            }
            behavior.BehaviorType = BehaviorType.InferenceOnly;
            behavior.DeterministicInference = true;
        }
    }
}
