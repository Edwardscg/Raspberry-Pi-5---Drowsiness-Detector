import lgpio

class Buzzer:
    def __init__(self, gpio_handle, pin, frequency_hz=2000, duty_cycle=50):
        self.h = gpio_handle
        self.pin = pin
        self.frequency_hz = frequency_hz
        self.duty_cycle = duty_cycle
        self._is_on = False

        lgpio.gpio_claim_output(self.h, self.pin)

    def on(self):
        if not self._is_on:
            lgpio.tx_pwm(self.h, self.pin, self.frequency_hz, self.duty_cycle)
            self._is_on = True

    def off(self):
        if self._is_on:
            lgpio.tx_pwm(self.h, self.pin, 0, 0)
            self._is_on = False

    def is_on(self):
        return self._is_on

    def cleanup(self):
        self.off()