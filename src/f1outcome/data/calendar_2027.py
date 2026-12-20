"""2027 race starts announced by Formula 1 and the FIA on 9 December 2026.

Fallback when Jolpica has not published the season yet. The live feed takes
precedence. Testing and Sprints are intentionally not included.
https://www.formula1.com/en/latest/article/official-grand-prix-start-times-for-2027-f1-season-confirmed.1rQfmyNMmlfKoSXqRXuP6G
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

_RACES = [
    ("03-14", 18, "Asia/Bahrain", "Bahrain", "bahrain", "Bahrain International Circuit", "Bahrain"),
    ("03-21", 21, "Asia/Riyadh", "Saudi Arabian", "jeddah", "Jeddah Corniche Circuit", "Saudi Arabia"),
    ("04-04", 15, "Australia/Melbourne", "Australian", "albert_park", "Albert Park Grand Prix Circuit", "Australia"),
    ("04-11", 15, "Asia/Tokyo", "Japanese", "suzuka", "Suzuka Circuit", "Japan"),
    ("04-18", 15, "Asia/Shanghai", "Chinese", "shanghai", "Shanghai International Circuit", "China"),
    ("05-02", 16, "America/New_York", "Miami", "miami", "Miami International Autodrome", "USA"),
    ("05-23", 16, "America/Toronto", "Canadian", "villeneuve", "Circuit Gilles Villeneuve", "Canada"),
    ("06-06", 16, "Europe/Monaco", "Monaco", "monaco", "Circuit de Monaco", "Monaco"),
    ("06-20", 16, "Europe/Lisbon", "Portuguese", "portimao", "Autódromo Internacional do Algarve", "Portugal"),
    ("07-04", 14, "Europe/London", "British", "silverstone", "Silverstone Circuit", "UK"),
    ("07-11", 15, "Europe/Vienna", "Austrian", "red_bull_ring", "Red Bull Ring", "Austria"),
    ("07-18", 15, "Europe/Brussels", "Belgian", "spa", "Circuit de Spa-Francorchamps", "Belgium"),
    ("08-01", 15, "Europe/Budapest", "Hungarian", "hungaroring", "Hungaroring", "Hungary"),
    ("09-05", 15, "Europe/Rome", "Italian", "monza", "Autodromo Nazionale Monza", "Italy"),
    ("09-12", 15, "Europe/Madrid", "Spanish", "madring", "Madring", "Spain"),
    ("09-26", 15, "Asia/Baku", "Azerbaijan", "baku", "Baku City Circuit", "Azerbaijan"),
    ("10-03", 15, "Europe/Istanbul", "Turkish", "istanbul", "Istanbul Park", "Turkey"),
    ("10-10", 20, "Asia/Singapore", "Singapore", "marina_bay", "Marina Bay Street Circuit", "Singapore"),
    ("10-24", 14, "America/Chicago", "United States", "americas", "Circuit of the Americas", "USA"),
    ("10-31", 14, "America/Mexico_City", "Mexico City", "rodriguez", "Autódromo Hermanos Rodríguez", "Mexico"),
    ("11-07", 14, "America/Sao_Paulo", "São Paulo", "interlagos", "Autódromo José Carlos Pace", "Brazil"),
    ("11-20", 20, "America/Los_Angeles", "Las Vegas", "las_vegas", "Las Vegas Strip Circuit", "USA"),
    ("12-05", 19, "Asia/Qatar", "Qatar", "losail", "Lusail International Circuit", "Qatar"),
    ("12-12", 17, "Asia/Dubai", "Abu Dhabi", "yas_marina", "Yas Marina Circuit", "UAE"),
]


def official_2027_schedule() -> list[dict]:
    races = []
    for rnd, (day, hour, zone, name, circuit_id, circuit_name, country) in enumerate(_RACES, 1):
        date = f"2027-{day}"
        start = datetime.fromisoformat(date).replace(hour=hour, tzinfo=ZoneInfo(zone))
        races.append({
            "season": 2027, "round": rnd, "raceId": f"2027_{rnd}",
            "raceName": f"{name} Grand Prix", "date": date,
            "startTime": start.astimezone(timezone.utc).isoformat(),
            "circuitId": circuit_id, "circuitName": circuit_name, "country": country,
            "source": "official_2027_snapshot",
        })
    return races
