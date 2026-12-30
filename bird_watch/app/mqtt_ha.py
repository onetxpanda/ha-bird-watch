"""Home Assistant MQTT Auto-Discovery + live BirdNET-Go MQTT subscriber."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.request
from typing import Any, Callable

import paho.mqtt.client as mqtt

log = logging.getLogger("bird_watch.mqtt")


def _discover_supervisor_mqtt() -> dict[str, Any] | None:
    token = os.environ.get("SUPERVISOR_TOKEN")
    if not token:
        return None
    try:
        req = urllib.request.Request(
            "http://supervisor/services/mqtt",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode("utf-8"))
        data = body.get("data") or {}
        if data.get("host"):
            return data
    except Exception as exc:
        log.warning("Could not query Supervisor MQTT service: %s", exc)
    return None


class BirdWatchMQTT:
    """Publishes Bird Watch HA Discovery entities and subscribes to BirdNET-Go audio events."""

    def __init__(
        self,
        birdnet_topic: str = "birdnet",
        on_birdnet_audio: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.birdnet_topic = (birdnet_topic or "birdnet").strip("/")
        self.on_birdnet_audio = on_birdnet_audio
        self.base_topic = "bird_watch"
        self.connected = False
        self.last_error: str | None = None
        self._client: mqtt.Client | None = None
        self._zones: list[dict[str, Any]] = []
        self._presence_timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def start(self, zones: list[dict[str, Any]]) -> None:
        self._zones = zones
        cfg = _discover_supervisor_mqtt()
        if not cfg:
            self.last_error = "MQTT service unavailable"
            log.warning("MQTT disabled: Supervisor MQTT service not found")
            return

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="ha-bird-watch")
        if cfg.get("username"):
            client.username_pw_set(cfg["username"], cfg.get("password") or "")
        client.will_set(f"{self.base_topic}/availability", "offline", retain=True)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message

        try:
            client.connect_async(cfg["host"], int(cfg.get("port") or 1883), keepalive=60)
            client.loop_start()
            self._client = client
            log.info("Connecting to MQTT broker %s:%s", cfg["host"], cfg.get("port", 1883))
        except Exception as exc:
            self.last_error = str(exc)
            log.warning("MQTT connect failed: %s", exc)

    def stop(self) -> None:
        with self._lock:
            for t in self._presence_timers.values():
                t.cancel()
            self._presence_timers.clear()
        if self._client:
            try:
                self._client.publish(f"{self.base_topic}/availability", "offline", retain=True)
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass

    def _device_info(self) -> dict[str, Any]:
        return {
            "identifiers": ["ha_bird_watch"],
            "name": "Bird Watch",
            "manufacturer": "Bird Watch",
            "model": "Visual + Audio Bird Detector",
        }

    def _on_connect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        self.connected = True
        self.last_error = None
        log.info("MQTT connected (%s)", reason_code)
        client.publish(f"{self.base_topic}/availability", "online", retain=True)
        if self.birdnet_topic:
            client.subscribe(self.birdnet_topic)
            client.subscribe(f"{self.birdnet_topic}/#")
            log.info("Subscribed to BirdNET-Go MQTT topic '%s'", self.birdnet_topic)
        self.publish_discovery(self._zones)

    def _on_disconnect(self, client: mqtt.Client, userdata: Any, disconnect_flags: Any, reason_code: Any, properties: Any = None) -> None:
        self.connected = False

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        if not self.on_birdnet_audio:
            return
        try:
            data = json.loads(msg.payload.decode("utf-8"))
            if isinstance(data, dict) and any(
                k in data for k in ("CommonName", "common_name", "commonName", "ScientificName", "scientific_name")
            ):
                self.on_birdnet_audio(data)
        except Exception:
            pass

    def publish_discovery(self, zones: list[dict[str, Any]]) -> None:
        self._zones = zones
        if not self._client or not self.connected:
            return
        dev = self._device_info()
        avail = f"{self.base_topic}/availability"

        entities: list[tuple[str, str, dict[str, Any]]] = [
            (
                "binary_sensor",
                "bird_watch_presence",
                {
                    "name": "Bird Present",
                    "unique_id": "bird_watch_presence",
                    "device_class": "occupancy",
                    "icon": "mdi:bird",
                    "state_topic": f"{self.base_topic}/presence",
                    "payload_on": "ON",
                    "payload_off": "OFF",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                "sensor",
                "bird_watch_last_species",
                {
                    "name": "Last Bird Species",
                    "unique_id": "bird_watch_last_species",
                    "icon": "mdi:bird",
                    "state_topic": f"{self.base_topic}/last_species",
                    "json_attributes_topic": f"{self.base_topic}/last_sighting_attrs",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                "sensor",
                "bird_watch_daily_visits",
                {
                    "name": "Bird Visits Today",
                    "unique_id": "bird_watch_daily_visits",
                    "icon": "mdi:counter",
                    "state_class": "total_increasing",
                    "state_topic": f"{self.base_topic}/daily_visits",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                "sensor",
                "bird_watch_species_today",
                {
                    "name": "Bird Species Today",
                    "unique_id": "bird_watch_species_today",
                    "icon": "mdi:format-list-bulleted",
                    "state_topic": f"{self.base_topic}/species_today",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                "camera",
                "bird_watch_latest_crop",
                {
                    "name": "Latest Bird Crop",
                    "unique_id": "bird_watch_latest_crop",
                    "topic": f"{self.base_topic}/latest_crop",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
        ]

        for z in zones:
            if z.get("kind") != "nest" or not z.get("enabled", True):
                continue
            zid = z["id"]
            entities.append(
                (
                    "binary_sensor",
                    f"bird_watch_zone_{zid}",
                    {
                        "name": f"{z['name']} Occupied",
                        "unique_id": f"bird_watch_zone_{zid}",
                        "device_class": "occupancy",
                        "icon": "mdi:bird",
                        "state_topic": f"{self.base_topic}/zone/{zid}",
                        "payload_on": "ON",
                        "payload_off": "OFF",
                        "availability_topic": avail,
                        "device": dev,
                    },
                )
            )

        for domain, obj_id, cfg in entities:
            self._client.publish(
                f"homeassistant/{domain}/{obj_id}/config",
                json.dumps(cfg),
                retain=True,
            )
        # Initialize presence OFF if not currently active
        self._client.publish(f"{self.base_topic}/presence", "OFF", retain=True)
        for z in zones:
            if z.get("kind") == "nest" and z.get("enabled", True):
                self._client.publish(f"{self.base_topic}/zone/{z['id']}", "OFF", retain=True)

    def publish_sighting(
        self,
        sighting: dict[str, Any],
        stats: dict[str, Any],
        crop_bytes: bytes | None = None,
        hold_s: float = 45.0,
    ) -> None:
        if not self._client or not self.connected:
            return
        sp = sighting.get("effective_species") or sighting.get("species") or "Unknown Bird"
        self._client.publish(f"{self.base_topic}/last_species", sp, retain=True)
        attrs = {
            "sighting_id": sighting["id"],
            "scientific_name": sighting.get("effective_scientific") or "",
            "visual_species": sighting.get("visual_species") or "",
            "visual_confidence": sighting.get("visual_confidence", 0.0),
            "fused_confidence": sighting.get("fused_confidence", 0.0),
            "yolo_confidence": sighting.get("yolo_confidence", 0.0),
            "zone_id": sighting.get("zone_id") or "",
            "zone_name": sighting.get("zone_name") or "",
            "behavior": sighting.get("behavior") or "",
            "from_zone": sighting.get("from_zone") or "",
            "to_zone": sighting.get("to_zone") or "",
            "audio_confirmed": bool(sighting.get("audio_confirmed")),
            "audio_species": sighting.get("audio_species") or "",
            "audio_source": sighting.get("audio_source") or "",
            "audio_delta_s": sighting.get("audio_delta_s"),
            "frames_voted": sighting.get("frames_voted", 1),
            "timestamp": sighting.get("ts"),
        }
        self._client.publish(f"{self.base_topic}/last_sighting_attrs", json.dumps(attrs), retain=True)
        self._client.publish(f"{self.base_topic}/daily_visits", str(stats.get("today_sightings", 0)), retain=True)
        self._client.publish(f"{self.base_topic}/species_today", str(stats.get("unique_species_today", 0)), retain=True)
        if crop_bytes:
            self._client.publish(f"{self.base_topic}/latest_crop", crop_bytes, retain=True)

        # Pulse presence ON with auto-clear timer
        self._pulse_topic(f"{self.base_topic}/presence", hold_s)
        zid = sighting.get("zone_id")
        if zid:
            self._pulse_topic(f"{self.base_topic}/zone/{zid}", hold_s)

    def publish_stats(self, stats: dict[str, Any]) -> None:
        if not self._client or not self.connected:
            return
        self._client.publish(f"{self.base_topic}/daily_visits", str(stats.get("today_sightings", 0)), retain=True)
        self._client.publish(f"{self.base_topic}/species_today", str(stats.get("unique_species_today", 0)), retain=True)
        latest = stats.get("latest")
        if latest:
            self._client.publish(
                f"{self.base_topic}/last_species",
                latest.get("effective_species") or latest.get("species") or "Unknown Bird",
                retain=True,
            )

    def _pulse_topic(self, topic: str, hold_s: float) -> None:
        if not self._client:
            return
        self._client.publish(topic, "ON", retain=True)
        with self._lock:
            old = self._presence_timers.pop(topic, None)
            if old:
                old.cancel()
            t = threading.Timer(hold_s, self._clear_topic, args=(topic,))
            t.daemon = True
            t.start()
            self._presence_timers[topic] = t

    def _clear_topic(self, topic: str) -> None:
        if self._client and self.connected:
            self._client.publish(topic, "OFF", retain=True)
