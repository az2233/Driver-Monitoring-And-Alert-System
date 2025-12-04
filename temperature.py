import random

TEMP_THRESHOLD = 40  # degrees Celsius

def get_temperature():
    # Simulate with random value
    temp = random.uniform(20, 45)
    return temp

def monitor_temperature():
    temp = get_temperature()
    print(f"Current temperature: {temp:.2f}°C")

    if temp > TEMP_THRESHOLD:
        return True, temp
    return False, temp
