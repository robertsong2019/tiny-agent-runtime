"""
Edge agent example — runs on Raspberry Pi / Jetson Nano / any Linux SBC.
Demonstrates hardware interaction tools.
"""

from tiny_agent import Agent, tool
import os

@tool(
    "gpio_read",
    "Read a GPIO pin value (simulated)",
    {
        "type": "object",
        "properties": {
            "pin": {"type": "integer", "description": "GPIO pin number"}
        },
        "required": ["pin"],
    },
)
def gpio_read(pin: int) -> str:
    """On real hardware, use RPi.GPIO or gpiozero."""
    try:
        # Try reading from actual sysfs (Linux)
        with open(f"/sys/class/gpio/gpio{pin}/value") as f:
            return f"GPIO{pin} = {f.read().strip()}"
    except FileNotFoundError:
        return f"GPIO{pin} = 0 (simulated — pin not available)"


@tool(
    "system_stats",
    "Get system CPU, memory, and disk stats",
    {"type": "object", "properties": {}, "required": []},
)
def system_stats() -> str:
    stats = []
    # CPU temp (Pi/Jetson)
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            temp = int(f.read().strip()) / 1000
            stats.append(f"CPU Temp: {temp}°C")
    except FileNotFoundError:
        pass

    # Memory
    try:
        with open("/proc/meminfo") as f:
            lines = f.read()
            for key in ["MemTotal", "MemAvailable"]:
                for line in lines.split("\n"):
                    if line.startswith(key):
                        mb = int(line.split()[1]) / 1024
                        stats.append(f"{key}: {mb:.0f} MB")
    except Exception:
        pass

    # Uptime
    try:
        with open("/proc/uptime") as f:
            secs = float(f.read().split()[0])
            hours = secs / 3600
            stats.append(f"Uptime: {hours:.1f} hours")
    except Exception:
        pass

    return "\n".join(stats) if stats else "System stats unavailable"


@tool(
    "list_sensors",
    "List available hardware sensors",
    {"type": "object", "properties": {}, "required": []},
)
def list_sensors() -> str:
    sensors = []
    # Check common sensor paths
    for path in ["/sys/class/thermal", "/sys/class/hwmon"]:
        if os.path.exists(path):
            sensors.extend(os.listdir(path))
    return f"Available sensors: {sensors}" if sensors else "No hardware sensors found"


def edge_agent():
    """Create an agent optimized for edge/hardware monitoring."""
    return Agent(
        system=(
            "You are an edge device monitoring agent. "
            "Check system stats, read sensors, and report device health. "
            "Be concise — this device has limited resources."
        ),
        model=os.environ.get("AGENT_MODEL", "gpt-4o-mini"),
    )


if __name__ == "__main__":
    agent = edge_agent()
    print(agent.run("Check the system health and report any concerns."))
