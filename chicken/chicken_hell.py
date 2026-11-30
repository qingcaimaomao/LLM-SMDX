import time
import random
import os
import sys

WIDTH = 60
HEIGHT = 60

try:
    while True:
        os.system('cls' if os.name == 'nt' else 'clear')
        
        for _ in range(70):
            x = random.randint(0, WIDTH)
            y = random.randint(0, HEIGHT)
            
            chicken = random.choice(["🐔", "🐣", "🐥"])
            
            sys.stdout.write(f"\033[{y};{x*2}H{chicken}")
            
        sys.stdout.flush()
        
        time.sleep(0.1)
        
except KeyboardInterrupt:
    print("\n\n🥚→🐣→🐥→🐔→🍗")
    # chickenchickenchickenchickenchickenchickenchickenchickenchickenchickenchickenchickenchicken
