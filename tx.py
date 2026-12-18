import numpy as np
import matplotlib.pyplot as plt

num_symbols = 12
sps = 16  #16 tiny time slices per pulse

#Pick 12 random numbers from 0 to 3
np.random.seed(42)
indices = np.random.randint(0, 4, size=num_symbols)

#Map each number (0..3) to a PAM4 voltage and a Gray coded bit pair
levels = np.array([-3, -1, 1, 3])
gray_bits = ["00", "01", "11", "10"]

symbols = levels[indices]
bits = [gray_bits[i] for i in indices]

print("Bits sent:    ", " ".join(bits))
print("Voltages sent:", symbols)

#Stretch each pulse across 16 time slices to build a continuous wave
waveform = np.repeat(symbols, sps)

#To draw the graph and save a copy as an image
plt.figure(figsize=(10, 4))
plt.plot(waveform, linewidth=2)
plt.yticks([-3, -1, 1, 3])
plt.xlabel("Time (sample slices)")
plt.ylabel("Voltage Level")
plt.title("Stage 1: Clean PAM4 Transmitter Waveform")
plt.grid(True)

plt.savefig("tx.png")
print("Saved graph to tx.png")
plt.show()