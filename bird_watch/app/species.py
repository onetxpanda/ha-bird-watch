"""Default regional backyard/nesting bird checklist and species normalization."""

from __future__ import annotations

# Curated starter list of common North American / Southern US porch, cavity, and backyard birds.
# Automatically merged with all species detected by BirdNET-Go and any user-added species.
DEFAULT_SPECIES: list[tuple[str, str]] = [
    ("Carolina Wren", "Thryothorus ludovicianus"),
    ("Bewick's Wren", "Thryomanes bewickii"),
    ("House Wren", "Troglodytes aedon"),
    ("Black-crested Titmouse", "Baeolophus atricristatus"),
    ("Tufted Titmouse", "Baeolophus bicolor"),
    ("Carolina Chickadee", "Poecile carolinensis"),
    ("House Finch", "Haemorhous mexicanus"),
    ("House Sparrow", "Passer domesticus"),
    ("Northern Cardinal", "Cardinalis cardinalis"),
    ("Northern Mockingbird", "Mimus polyglottos"),
    ("Mourning Dove", "Zenaida macroura"),
    ("White-winged Dove", "Zenaida asiatica"),
    ("Inca Dove", "Columbina inca"),
    ("Eastern Phoebe", "Sayornis phoebe"),
    ("Barn Swallow", "Hirundo rustica"),
    ("Blue Jay", "Cyanocitta cristata"),
    ("American Robin", "Turdus migratorius"),
    ("Eastern Bluebird", "Sialia sialis"),
    ("Ruby-crowned Kinglet", "Corthylio calendula"),
    ("Golden-crowned Kinglet", "Regulus satrapa"),
    ("Yellow-rumped Warbler", "Setophaga coronata"),
    ("Orange-crowned Warbler", "Leiothlypis celata"),
    ("Red-breasted Nuthatch", "Sitta canadensis"),
    ("Golden-fronted Woodpecker", "Melanerpes aurifrons"),
    ("Ladder-backed Woodpecker", "Dryobates scalaris"),
    ("Downy Woodpecker", "Dryobates pubescens"),
    ("Red-bellied Woodpecker", "Melanerpes carolinus"),
    ("Lesser Goldfinch", "Spinus psaltria"),
    ("American Goldfinch", "Spinus tristis"),
    ("Chipping Sparrow", "Spizella passerina"),
    ("White-throated Sparrow", "Zonotrichia albicollis"),
    ("White-crowned Sparrow", "Zonotrichia leucophrys"),
    ("Dark-eyed Junco", "Junco hyemalis"),
    ("Cedar Waxwing", "Bombycilla cedrorum"),
    ("Painted Bunting", "Passerina ciris"),
    ("Summer Tanager", "Piranga rubra"),
    ("Ruby-throated Hummingbird", "Archilochus colubris"),
    ("Black-chinned Hummingbird", "Archilochus alexandri"),
    ("Great-tailed Grackle", "Quiscalus mexicanus"),
    ("Common Grackle", "Quiscalus quiscula"),
    ("European Starling", "Sturnus vulgaris"),
    ("Brown-headed Cowbird", "Molothrus ater"),
    ("Red-winged Blackbird", "Agelaius phoeniceus"),
    ("American Crow", "Corvus brachyrhynchos"),
    ("Blue-gray Gnatcatcher", "Polioptila caerulea"),
    ("Great Crested Flycatcher", "Myiarchus crinitus"),
    ("Scissor-tailed Flycatcher", "Tyrannus forficatus"),
    ("Purple Martin", "Progne subis"),
    ("Cooper's Hawk", "Astur cooperii"),
    ("Red-shouldered Hawk", "Buteo lineatus"),
    ("Eastern Screech-Owl", "Megascops asio"),
]


def normalize_species_key(name: str) -> str:
    return " ".join((name or "").strip().lower().split())


def merge_species_lists(
    existing: list[dict],
    birdnet_species: list[dict],
) -> list[dict]:
    """Merge curated defaults + BirdNET-Go species + user entries cleanly without duplicates."""
    by_sci: dict[str, dict] = {}
    by_com: dict[str, dict] = {}

    def _add(common: str, sci: str, source: str, enabled: bool = True, audio_count: int = 0) -> None:
        common = (common or "").strip()
        sci = (sci or "").strip()
        if not common:
            return
        k_sci = normalize_species_key(sci)
        k_com = normalize_species_key(common)
        hit = (by_sci.get(k_sci) if k_sci else None) or by_com.get(k_com)
        if hit:
            if sci and not hit.get("scientific_name"):
                hit["scientific_name"] = sci
                by_sci[k_sci] = hit
            if audio_count > hit.get("audio_count", 0):
                hit["audio_count"] = audio_count
            if source == "user":
                hit["enabled"] = enabled
                hit["source"] = "user"
            elif source == "birdnet" and hit.get("source") == "default":
                hit["source"] = "birdnet+default"
            return
        row = {
            "common_name": common,
            "scientific_name": sci,
            "source": source,
            "enabled": enabled,
            "audio_count": audio_count,
        }
        if k_sci:
            by_sci[k_sci] = row
        by_com[k_com] = row

    for common, sci in DEFAULT_SPECIES:
        _add(common, sci, "default", True, 0)

    for b in birdnet_species:
        _add(
            b.get("common_name") or b.get("commonName") or "",
            b.get("scientific_name") or b.get("scientificName") or "",
            "birdnet",
            True,
            int(b.get("count") or 0),
        )

    for e in existing:
        _add(
            e.get("common_name") or "",
            e.get("scientific_name") or "",
            e.get("source") or "user",
            bool(e.get("enabled", True)),
            int(e.get("audio_count") or 0),
        )

    # Deduplicate values preserving order by audio_count desc, then common_name
    seen_ids: set[int] = set()
    out: list[dict] = []
    for row in list(by_com.values()):
        if id(row) not in seen_ids:
            seen_ids.add(id(row))
            out.append(row)
    out.sort(key=lambda r: (-int(r.get("audio_count") or 0), r["common_name"].lower()))
    return out
