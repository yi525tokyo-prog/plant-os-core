// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-PlantOS-Commercial
#ifndef UIS_MPC_H
#define UIS_MPC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Number of UIS ports on AC Infinity Controller 69 Pro / AI+ */
#define UIS_PORT_COUNT 8

/* Device types matching UIS port assignments */
#define UIS_DEVICE_NONE             0
#define UIS_DEVICE_EXHAUST_FAN      1
#define UIS_DEVICE_CIRCULATION_FAN  2
#define UIS_DEVICE_GROW_LIGHT       3
#define UIS_DEVICE_HUMIDIFIER       4
#define UIS_DEVICE_HEATER           5
#define UIS_DEVICE_WATER_PUMP       6

/* Crop stage presets */
#define UIS_STAGE_PROPAGATION       0
#define UIS_STAGE_VEG               1
#define UIS_STAGE_FLOWER            2

/* Crop metabolic profiles (Plant-OS Core) */
#define UIS_CROP_LEAFY_GREENS       0
#define UIS_CROP_FRUITING           1
#define UIS_CROP_ROOT_OR_HERB       2
#define UIS_CROP_CUSTOM             3

/* Fault flags bitmask */
#define UIS_FAULT_NONE                 0U
#define UIS_FAULT_THERMAL_RUNAWAY      (1U << 0)
#define UIS_FAULT_SENSOR_DROPOUT       (1U << 1)
#define UIS_FAULT_SENSOR_LOSS_FAILSAFE (1U << 2)

/* State of a single UIS port (port_id: 1..=8, current_level: 0..=10) */
typedef struct {
    uint8_t port_id;
    uint8_t device_type;
    uint8_t current_level;
    uint8_t _reserved;
} UisPortState;

/* Static configuration passed to uis_mpc_init */
typedef struct {
    uint8_t crop_stage;
    uint8_t min_air_exchange_level;
    uint8_t crop_profile;
    uint8_t _reserved[5];
    double target_vpd_kpa;          /* <= 0 uses stage default */
    double target_dli;              /* <= 0 uses stage default (mol/m^2/day) */
    double photoperiod_hours;       /* <= 0 uses stage default (hours) */
    double max_ppfd;                /* <= 0 uses 900.0 umol/m^2/s */
    double temp_min_c;              /* <= 0 uses stage default */
    double temp_max_c;              /* <= 0 uses stage default */
    double thermal_runaway_c;       /* <= 0 uses 35.0 C */
    double start_time_of_day_sec;   /* 0.0..86400.0 */
    double canopy_area_m2;          /* 0.25..10000.0 (<= 0 uses 1.48 m^2) */
    double installed_led_watts;     /* <= 0 scales from 500 W / 1.48 m^2 */
    double energy_cost_per_kwh;     /* <= 0 uses 0.18 USD/kWh */
    double water_cost_per_l;        /* <= 0 uses 0.002 USD/L */
    double nutrient_cost_per_g;     /* <= 0 uses 0.015 USD/g */
} UisConfig;

/* Per-tick telemetry matching AC Infinity Controller 69 Pro */
typedef struct {
    double dt_sec;
    double inside_temp_c;
    double inside_rh;
    double inside_vpd_kpa;          /* NaN or < 0 => computed from inside_temp_c & inside_rh */
    double outside_temp_c;
    double outside_rh;
    double co2_ppm;                 /* NaN => None */
    double soil_moisture_pct;       /* NaN => None */
    UisPortState port_states[UIS_PORT_COUNT];
} TelemetryInput;

/* Exact integer PWM outputs (0..=10) for ports 1..=8 + bio-economic telemetry */
typedef struct {
    uint8_t port_levels[UIS_PORT_COUNT];
    uint32_t fault_flags;
    uint32_t _reserved;
    double target_vpd_kpa;
    double predicted_vpd_kpa;
    double dli_accumulated_today;
    uint8_t sys_id_converged;
    uint8_t _pad[7];
    double estimated_fresh_yield_g;
    double estimated_dry_mass_g;
    double grams_per_kwh;
    double stomatal_conductance;
    double estimated_root_ec_ms;
    double estimated_lai;
} ControlOutput;

/* Online RLS learned physical tent parameters */
typedef struct {
    double thermal_capacitance_j_per_k;
    double air_exchange_rate_per_level;
    double led_heat_c_per_s_per_level;
    double led_heat_w_per_level;
    double heater_c_per_s_per_level;
    double passive_loss_rate;
    double humidifier_rate_per_level;
    double moisture_exchange_rate_per_level;
    double canopy_transpiration_rate;
    double valid_elapsed_sec;
    uint32_t update_count;
    uint8_t converged;
    uint8_t _pad[3];
} LearnedParams;

/* Initialize an engine instance in the static zero-allocation pool.
 * Returns handle >= 0 on success, or -1 on error (null config or pool full). */
int32_t uis_mpc_init(const UisConfig *config);

/* Execute one control step.
 * Returns 0 on success, or -1 on invalid handle / null pointer. */
int32_t uis_mpc_step(int32_t handle, const TelemetryInput *telemetry, ControlOutput *output);

/* Retrieve online learned parameters from RLS system identification.
 * Returns 0 on success, or -1 on invalid handle / null pointer. */
int32_t uis_mpc_get_learned_params(int32_t handle, LearnedParams *out);

/* Release an engine slot back to the static pool.
 * Returns 0 on success, or -1 on invalid handle. */
int32_t uis_mpc_destroy(int32_t handle);

/* Exact byte size of a single engine instance (for MCU RAM budgeting). */
size_t uis_mpc_engine_size_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* UIS_MPC_H */
