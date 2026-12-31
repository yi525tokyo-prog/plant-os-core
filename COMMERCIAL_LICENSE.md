# Plant-OS Core — Commercial License Terms

`Plant-OS Core` is dual-licensed under:

1. **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [LICENSE](LICENSE).
2. **Plant-OS Commercial License (`LicenseRef-PlantOS-Commercial`)** — summarized below.

## Why Dual Licensing

- **Open-Source & Academic Freedom**: Hobbyists, educators, and academic researchers can use, study, modify, and contribute hardware drivers freely under AGPL-3.0 at no cost, provided derivative works and network-interacted deployments disclose complete corresponding source code.
- **Commercial Protection**: Hardware OEMs, appliance manufacturers, closed-source mobile/cloud platforms, and commercial farms that wish to embed the 712-byte `#![no_std]` kernel into proprietary MCU firmware or closed infrastructure **without** AGPL-3.0 source-disclosure obligations must obtain a Commercial License.

## Standard Licensing Tiers

| Tier | Target Use Case | Pricing | Key Terms |
|---|---|---:|---|
| **Community / Academic** | Open-source projects, hobbyists, university research | **$0** | AGPL-3.0 copyleft; full source disclosure required (including network use) |
| **OEM Hardware License** | Smart controllers, grow tents, hydroponic appliances, IoT gateways | **$2.50 / unit** royalty *or* **$50,000 / year** flat buyout | Proprietary firmware embedding, no source disclosure, IP indemnity, priority HAL integration support |
| **Commercial Farm / Enterprise** | Greenhouses, vertical farms, multi-site CEA operators | **$0.50 / m² / month** active canopy *or* **15%** verified energy-savings revenue share | Proprietary cloud/PLC deployment, multi-site orchestration rights, SLA & calibration support |

Custom multi-year OEM volume schedules and white-label engineering engagements are available upon request.

## What a Commercial License Grants

- Worldwide right to link, compile, flash, and distribute `Plant-OS Core` inside closed-source embedded firmware (`ESP32`, `ARM Cortex-M`, `RISC-V`, custom ASICs) or proprietary cloud/edge microservices.
- Full exemption from AGPL-3.0 copyleft and remote-network source-disclosure obligations.
- Direct engineering support for custom HAL drivers (`Modbus/PLC`, `BACnet`, `MQTT`, proprietary PWM buses), crop-profile calibration, and firmware memory/latency certification.
- Optional IP indemnification and enterprise SLA under the executed Master License Agreement (MLA).

## Contributor License Agreement (CLA) Notice

By submitting a pull request, patch, driver, or other contribution to `Plant-OS Core`, you agree that the project maintainer may distribute your contribution under **both** `AGPL-3.0-only` and `LicenseRef-PlantOS-Commercial` (outbound dual-licensing rights), while you retain copyright to your original work.

If your organization cannot grant outbound dual-licensing rights, please open an issue before submitting a patch.

## Licensing & OEM Inquiries

- **OEM / Commercial Quotes**: Open a [GitHub Issue](https://github.com/yi525tokyo-prog/plant-os-core/issues) with the label `licensing` to initiate a commercial quote or evaluation agreement.
- **Public Questions / Drivers**: Open a [GitHub Discussion](https://github.com/yi525tokyo-prog/plant-os-core/discussions) in this repository.
- **Response Target**: Commercial quotes and evaluation agreements within 2 business days.

---

*Note: This document provides a commercial summary and pricing guide. Governing legal rights and obligations are defined exclusively by the executed Plant-OS Commercial License Agreement or, if no commercial agreement is in place, by [LICENSE](LICENSE) (GNU AGPL-3.0).*
