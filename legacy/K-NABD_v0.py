charge = 0
threshold = 10
leak = 1
input_signal = 5

for step in range(1, 11):
    charge = charge + input_signal
    if charge >= threshold:
        print(f"الخطوة {step}: 🔥 نبضة! كانت الشحنة {charge}")
        charge = 0
    else:
        charge = charge - leak
        print(f"الخطوة {step}: الشحنة = {charge}")
