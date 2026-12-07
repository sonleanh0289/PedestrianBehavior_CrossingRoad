using HumanCrossing.Player;
using HumanCrossing.Trials;
using UnityEngine;

namespace HumanCrossing.Events
{
    [RequireComponent(typeof(Collider))]
    public sealed class GoalTrigger : MonoBehaviour
    {
        [SerializeField] private TrialManager trialManager;

        private void OnTriggerEnter(Collider other)
        {
            if (other.GetComponent<PlayerController>() != null)
            {
                trialManager.ReportGoalReached();
            }
        }

        public void Configure(TrialManager manager)
        {
            trialManager = manager;
        }
    }
}
