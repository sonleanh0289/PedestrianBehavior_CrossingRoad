# Unity source overlay

The `Assets/HumanCrossing/` directory is an overlay for an existing
Human Crossing project, not a complete Unity project. Apply it in a
**separate working copy** of the matching project to preserve the original
scenes and experiments. Keep the original asset `.meta` files so references
retain their GUIDs.

| Included scene | Windows player name | Purpose |
| --- | --- | --- |
| `CrossingVRV7Risk115Rear2Scene` | `CrossingVRV7Risk115Rear2` | Baseline and V1 training; ordinary Baseline evaluation |
| `CrossingVRV7Risk115NearTrafficEvalScene` | `CrossingVRV7Risk115NearTrafficEval` | Near-traffic Baseline evaluation |
| `CrossingVRV7Risk115FacingRecoveryEvalScene` | `CrossingVRV7Risk115FacingRecoveryEval` | V1 evaluation, ordinary and near traffic |

## Dependencies left outside this repository

- Unity 6000.4.1f1 with ML-Agents 4.0.3, Input System, AI Inference,
  and the matching project's URP and glTF import setup.
- The licensed source project's `Assets/HumanCrossing/Art/Generated/`
  and `Assets/HumanCrossing/Art/ThirdParty/` with their corresponding
  `.meta` files, or equivalent replacements with references remapped.
- The authorized reset catalog `Assets/HumanCrossing/Resources/VRV7Risk115TrainStarts51_20261115.json`
  and its original `.meta`. It is deliberately excluded because it was
  derived from private demonstrations.

## Build a local Windows player

Use Windows Standalone x86-64 with the Mono scripting backend and enable
only the scene for the player you intend to build. Keep the pedestrian's
Behavior Type at **Default** and its Model unset so the Python process
supplies actions. Use the exact player names above and place each complete
player in `Builds/<player-name>/` at the repository root. Keep these builds
local.

The export contains no Perception dependency in the agent or logger.
The 115-dimensional geometric risk observation remains unchanged. Because
this export does not include all Unity inputs, a player's exact historical
binary and hash should be taken from the private archive, not assumed to
match a rebuild from this source.
