import matplotlib.pyplot as plt
import os

# The loss values extracted from your terminal outputs
loss_std_02 = [
    0.027977, 0.010891, 0.009506, 0.008902, 0.008505, 0.008219, 0.008015,
    0.007851, 0.007723, 0.007612, 0.007495, 0.007418, 0.007330, 0.007256,
    0.007187, 0.007128, 0.007079, 0.007020, 0.006995, 0.006939, 0.006905,
    0.006860, 0.006839, 0.006812, 0.006781, 0.006768, 0.006724, 0.006702,
    0.006679, 0.006652, 0.006638, 0.006613, 0.006604, 0.006583, 0.006561
]

loss_std_05 = [
    0.027221, 0.016464, 0.015131, 0.014494, 0.013993, 0.013648, 0.013377,
    0.013153, 0.012965, 0.012787, 0.012649, 0.012539, 0.012397, 0.012280,
    0.012191, 0.012119, 0.012042, 0.011966, 0.011891, 0.011838, 0.011756,
    0.011701, 0.011664, 0.011612, 0.011539, 0.011521, 0.011473, 0.011425,
    0.011396, 0.011342, 0.011332, 0.011283, 0.011263, 0.011211, 0.011201
]

loss_augmented = [
    0.028640, 0.013811, 0.012152, 0.011479, 0.011155, 0.010708, 0.010625,
    0.010234, 0.010208, 0.010048, 0.009891, 0.009827, 0.009739, 0.009825,
    0.009573, 0.009538, 0.009496, 0.009469, 0.009449, 0.009439, 0.009390,
    0.009281, 0.009358, 0.009217, 0.009085, 0.009093, 0.009162, 0.008941,
    0.009057, 0.008942, 0.009100, 0.008904, 0.009107, 0.008963, 0.008838,
    0.008891, 0.008838, 0.008737, 0.008859, 0.008770, 0.008871, 0.008842,
    0.008843, 0.008774, 0.008805, 0.008696, 0.008729, 0.008688, 0.008637,
    0.008660, 0.008770, 0.008627, 0.008563, 0.008645, 0.008508, 0.008578,
    0.008784, 0.008646, 0.008591, 0.008655
]

# plotting figure
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(loss_std_02) + 1), loss_std_02, label='Model std=0.2 (35 epochs)', marker='o', markersize=3, color='blue')
plt.plot(range(1, len(loss_std_05) + 1), loss_std_05, label='Model std=0.5 (35 epochs)', marker='s', markersize=3, color='red')
plt.plot(range(1, len(loss_augmented) + 1), loss_augmented, label='Augmented Model (60 epochs)', marker='^', markersize=3, color='green', alpha=0.8)

plt.title('Training Loss Curves Comparison', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('MSE Loss', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

# saving the image
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/loss_curves_comparison.png", dpi=300, bbox_inches='tight')
print("📊 Plot saved to outputs/loss_curves_comparison.png")

plt.show()
