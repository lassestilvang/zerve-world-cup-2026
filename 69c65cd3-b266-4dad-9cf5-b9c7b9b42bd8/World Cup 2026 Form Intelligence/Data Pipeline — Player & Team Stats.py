
import pandas as pd
import numpy as np

np.random.seed(42)

# ── World Cup 2026 qualifying nations (32 teams) ──────────────────────────────
TEAMS = [
    "Brazil", "France", "England", "Spain", "Germany", "Argentina",
    "Portugal", "Netherlands", "Belgium", "Italy", "Croatia", "Uruguay",
    "Mexico", "USA", "Canada", "Japan", "South Korea", "Australia",
    "Senegal", "Morocco", "Nigeria", "Ghana", "Ecuador", "Colombia",
    "Switzerland", "Denmark", "Poland", "Serbia", "Tunisia", "Saudi Arabia",
    "Iran", "Wales",
]

# ── Realistic player pool ─────────────────────────────────────────────────────
PLAYER_POOL = {
    "Brazil":       [("Vinicius Jr","FW"),("Rodrygo","FW"),("Raphinha","FW"),("Paquetá","MF"),
                     ("Casemiro","MF"),("Bruno Guimarães","MF"),("Militão","CB"),("Marquinhos","CB"),
                     ("Danilo","RB"),("Wendell","LB"),("Alisson","GK"),("Endrick","FW"),
                     ("Gerson","MF"),("Fred","MF"),("Bremer","CB")],
    "France":       [("Mbappé","FW"),("Griezmann","FW"),("Dembélé","FW"),("Camavinga","MF"),
                     ("Tchouaméni","MF"),("Rabiot","MF"),("Upamecano","CB"),("Varane","CB"),
                     ("Theo Hernandez","LB"),("Pavard","RB"),("Maignan","GK"),("Thuram","FW"),
                     ("Coman","FW"),("Konaté","CB"),("Guendouzi","MF")],
    "England":      [("Bellingham","MF"),("Kane","FW"),("Saka","FW"),("Foden","MF"),
                     ("Rashford","FW"),("Rice","MF"),("Trippier","RB"),("Walker","RB"),
                     ("Stones","CB"),("Maguire","CB"),("Pickford","GK"),("Sterling","FW"),
                     ("Mount","MF"),("Alexander-Arnold","RB"),("Gordon","FW")],
    "Spain":        [("Pedri","MF"),("Gavi","MF"),("Yamal","FW"),("Ferran Torres","FW"),
                     ("Morata","FW"),("Rodri","MF"),("Carvajal","RB"),("Alba","LB"),
                     ("Laporte","CB"),("Le Normand","CB"),("Unai Simón","GK"),("Olmo","MF"),
                     ("Oyarzabal","FW"),("Jesús Navas","RB"),("Cucurella","LB")],
    "Germany":      [("Müller","FW"),("Gnabry","FW"),("Havertz","FW"),("Kimmich","MF"),
                     ("Goretzka","MF"),("Kroos","MF"),("Rüdiger","CB"),("Süle","CB"),
                     ("Raum","LB"),("Klostermann","RB"),("Neuer","GK"),("Sané","FW"),
                     ("Werner","FW"),("Gündogan","MF"),("Schlotterbeck","CB")],
    "Argentina":    [("Messi","FW"),("Di María","FW"),("Lautaro","FW"),("De Paul","MF"),
                     ("Mac Allister","MF"),("Enzo Fernández","MF"),("Romero","CB"),("Lisandro","CB"),
                     ("Molina","RB"),("Tagliafico","LB"),("Martínez","GK"),("Dybala","FW"),
                     ("Correa","FW"),("Lo Celso","MF"),("Pezzella","CB")],
    "Portugal":     [("Ronaldo","FW"),("B.Fernandes","MF"),("Bernardo","MF"),("Leão","FW"),
                     ("Félix","FW"),("Vitinha","MF"),("Dias","CB"),("Pepe","CB"),
                     ("Cancelo","RB"),("Guerreiro","LB"),("Costa","GK"),("Horta","FW"),
                     ("Moutinho","MF"),("Danilo Pereira","MF"),("Neves","MF")],
    "Netherlands":  [("Van Dijk","CB"),("De Jong","MF"),("Depay","FW"),("Dumfries","RB"),
                     ("Blind","LB"),("Klaassen","MF"),("Gakpo","FW"),("Bergwijn","FW"),
                     ("Gravenberch","MF"),("De Ligt","CB"),("Flekken","GK"),("Zirkzee","FW"),
                     ("Reijnders","MF"),("Frimpong","RB"),("Timber","CB")],
    "Belgium":      [("De Bruyne","MF"),("Hazard","FW"),("Lukaku","FW"),("Tielemans","MF"),
                     ("Witsel","MF"),("Vertonghen","CB"),("Alderweireld","CB"),("Meunier","RB"),
                     ("Thorgan Hazard","MF"),("Trossard","FW"),("Courtois","GK"),("Batshuayi","FW"),
                     ("Onana","MF"),("Castagne","RB"),("Denayer","CB")],
    "Italy":        [("Barella","MF"),("Verratti","MF"),("Chiesa","FW"),("Immobile","FW"),
                     ("Donnarumma","GK"),("Bonucci","CB"),("Chiellini","CB"),("Emerson","LB"),
                     ("Di Lorenzo","RB"),("Jorginho","MF"),("Raspadori","FW"),("Zaniolo","FW"),
                     ("Bastoni","CB"),("Tonali","MF"),("Frattesi","MF")],
    "Croatia":      [("Modric","MF"),("Kovacic","MF"),("Brozovic","MF"),("Perisic","FW"),
                     ("Kramaric","FW"),("Gvardiol","CB"),("Lovren","CB"),("Juranovic","RB"),
                     ("Sosa","LB"),("Livaković","GK"),("Vlasic","MF"),("Budimir","FW"),
                     ("Pasalic","MF"),("Sutalo","CB"),("Orsic","FW")],
    "Uruguay":      [("Valverde","MF"),("Suárez","FW"),("Cavani","FW"),("Bentancur","MF"),
                     ("Araujo","CB"),("Godin","CB"),("Nandez","MF"),("Olivera","LB"),
                     ("Vina","LB"),("Muslera","GK"),("Núñez","FW"),("De la Cruz","MF"),
                     ("Pellistri","FW"),("Ugarte","MF"),("Giménez","CB")],
    "Mexico":       [("Lozano","FW"),("Jiménez","FW"),("Herrera","MF"),("Guardado","MF"),
                     ("Álvarez","MF"),("Moreno","CB"),("Sánchez","CB"),("Gallardo","RB"),
                     ("Vega","FW"),("Ochoa","GK"),("Antuna","FW"),("Tecatito","FW"),
                     ("Rodríguez","MF"),("Romo","MF"),("Montes","CB")],
    "USA":          [("Pulisic","FW"),("McKennie","MF"),("Reyna","MF"),("Weah","FW"),
                     ("Adams","MF"),("Turner","GK"),("Dest","RB"),("Richards","CB"),
                     ("Ream","CB"),("Robinson","LB"),("Ferreira","FW"),("Musah","MF"),
                     ("Yueill","MF"),("Lletget","MF"),("Roldan","MF")],
    "Canada":       [("Davies","LB"),("David","FW"),("Buchanan","FW"),("Hutchinson","MF"),
                     ("Larin","FW"),("Vitoria","MF"),("Miller","CB"),("Adekugbe","LB"),
                     ("Borjan","GK"),("Johnston","CB"),("Hoilett","FW"),("Fraser","MF"),
                     ("Osorio","MF"),("Cavallini","FW"),("Arfield","MF")],
    "Japan":        [("Kubo","FW"),("Mitoma","FW"),("Kamada","MF"),("Endo","MF"),
                     ("Tomiyasu","RB"),("Yoshida","CB"),("Machino","FW"),("Minamino","FW"),
                     ("Gonda","GK"),("Nagatomo","LB"),("Furuhashi","FW"),("Itakura","CB"),
                     ("Moriwaki","MF"),("Sakai","RB"),("Tanaka","MF")],
    "South Korea":  [("Son","FW"),("Lee Kang-in","MF"),("Kim Min-jae","CB"),("Hwang Hee-chan","FW"),
                     ("Jung Woo-young","MF"),("Kim Tae-hwan","RB"),("Cho Gue-sung","FW"),
                     ("Hong Chul","LB"),("Kim Seung-gyu","GK"),("Lee Jae-sung","MF"),
                     ("Hwang In-beom","MF"),("Na Sang-ho","FW"),("Kwon Chang-hoon","MF"),
                     ("Oh Hyeon-gyu","FW"),("Kim Young-gwon","CB")],
    "Australia":    [("Mathew Leckie","FW"),("Mitch Duke","FW"),("Aaron Mooy","MF"),
                     ("Ajdin Hrustic","MF"),("Aziz Behich","LB"),("Harry Souttar","CB"),
                     ("Mat Ryan","GK"),("Nathaniel Atkinson","RB"),("Rhyan Grant","RB"),
                     ("Miloš Degenek","CB"),("Marco Tilio","FW"),("Denis Genreau","MF"),
                     ("Riley McGree","MF"),("Craig Goodwin","FW"),("Martin Boyle","FW")],
    "Senegal":      [("Mané","FW"),("Gueye","MF"),("Koulibaly","CB"),("Diatta","FW"),
                     ("Sarr","FW"),("Kouyaté","MF"),("Sabaly","RB"),("Ciss","RB"),
                     ("Mendy","GK"),("Diallo","LB"),("Diedhiou","FW"),("Ndiaye","MF"),
                     ("Jakobs","LB"),("Lopy","MF"),("Ballo-Touré","LB")],
    "Morocco":      [("Hakimi","RB"),("Ziyech","FW"),("En-Nesyri","FW"),("Amrabat","MF"),
                     ("Ounahi","MF"),("Saiss","CB"),("Aguerd","CB"),("Mazraoui","RB"),
                     ("Attiyat Allah","LB"),("Bounou","GK"),("Boufal","FW"),("Rahimi","FW"),
                     ("Benhaima","MF"),("El Kaabi","FW"),("El Yamiq","CB")],
    "Nigeria":      [("Osimhen","FW"),("Iwobi","MF"),("Lookman","FW"),("Ndidi","MF"),
                     ("Aina","RB"),("Troost-Ekong","CB"),("Collins","CB"),("Awaziem","CB"),
                     ("Uzoho","GK"),("Balogun","FW"),("Simon","FW"),("Aribo","MF"),
                     ("Onyeka","MF"),("Musa","FW"),("Chukwueze","FW")],
    "Ghana":        [("Partey","MF"),("Kudus","MF"),("Ayew","FW"),("Semenyo","FW"),
                     ("Salisu","CB"),("Amartey","CB"),("Mensah","CB"),("Lamptey","RB"),
                     ("Ati-Zigi","GK"),("Williams","FW"),("Kyeremateng","FW"),("Paintsil","FW"),
                     ("Abass","MF"),("Barnieh","FW"),("Andam","MF")],
    "Ecuador":      [("Caicedo","MF"),("Valencia","FW"),("Estrada","FW"),("Plata","FW"),
                     ("Preciado","RB"),("Porozo","CB"),("Torres","CB"),("Estupiñán","LB"),
                     ("Galíndez","GK"),("Gruezo","MF"),("Ibarra","FW"),("Sarmiento","MF"),
                     ("Arboleda","CB"),("Méndez","MF"),("Cifuentes","MF")],
    "Colombia":     [("Luis Díaz","FW"),("Cuadrado","RB"),("Falcao","FW"),("James","MF"),
                     ("Arias","RB"),("Ospina","GK"),("Dávila","FW"),("Cuesta","CB"),
                     ("Murillo","CB"),("Barrios","MF"),("Borja","FW"),("Carrascal","MF"),
                     ("Mojica","LB"),("Lerma","MF"),("Castilla","FW")],
    "Switzerland":  [("Shaqiri","FW"),("Xhaka","MF"),("Embolo","FW"),("Seferovic","FW"),
                     ("Akanji","CB"),("Elvedi","CB"),("Rodriguez","LB"),("Widmer","RB"),
                     ("Sommer","GK"),("Freuler","MF"),("Okafor","FW"),("Vargas","FW"),
                     ("Zakaria","MF"),("Rieder","MF"),("Stergiou","CB")],
    "Denmark":      [("Eriksen","MF"),("Christensen","CB"),("Dolberg","FW"),("Braithwaite","FW"),
                     ("Delaney","MF"),("Højbjerg","MF"),("Andersen","CB"),("Maehle","LB"),
                     ("Wass","RB"),("Schmeichel","GK"),("Skov Olsen","FW"),("Wind","FW"),
                     ("Damsgaard","MF"),("Lindstrøm","MF"),("Bah","RB")],
    "Poland":       [("Lewandowski","FW"),("Zieliński","MF"),("Milik","FW"),("Szymański","MF"),
                     ("Bednarek","CB"),("Glik","CB"),("Cash","RB"),("Rybus","LB"),
                     ("Szczęsny","GK"),("Krychowiak","MF"),("Klich","MF"),("Frankowski","FW"),
                     ("Skóraś","FW"),("Bielik","MF"),("Buksa","FW")],
    "Serbia":       [("Vlahović","FW"),("Tadic","FW"),("Milinkovic-Savic","MF"),("Kostic","FW"),
                     ("Lukic","MF"),("Gudelj","MF"),("Pavlovic","CB"),("Milenkovic","CB"),
                     ("Živković","RB"),("Lazović","LB"),("Rajković","GK"),("Jović","FW"),
                     ("Ilic","MF"),("Maksimović","MF"),("Spajic","CB")],
    "Tunisia":      [("Msakni","FW"),("Khazri","FW"),("Badri","MF"),("Sliti","MF"),
                     ("Meriah","CB"),("Talbi","CB"),("Bronn","CB"),("Drager","RB"),
                     ("Ben Mustapha","GK"),("Abdi","LB"),("Jebali","FW"),("Laidouni","MF"),
                     ("Skhiri","MF"),("Khenissi","FW"),("Bguir","FW")],
    "Saudi Arabia": [("Al-Dawsari","FW"),("Al-Shahrani","LB"),("Al-Bulaihi","CB"),("Kanno","MF"),
                     ("Al-Ghannam","MF"),("Sultan Al-Ghannam","MF"),("Al-Buraikan","FW"),
                     ("Al-Malki","RB"),("Al-Owais","GK"),("Al-Hamdan","FW"),("Al-Najei","MF"),
                     ("Saleh Al-Shehri","FW"),("Al-Abed","MF"),("Bahebri","FW"),("Tambakti","CB")],
    "Iran":         [("Taremi","FW"),("Jahanbakhsh","FW"),("Ezatolahi","MF"),("Hosseini","CB"),
                     ("Pouraliganji","CB"),("Mohammadi","LB"),("Hajsafi","LB"),("Gholizadeh","FW"),
                     ("Beiranvand","GK"),("Shojaei","MF"),("Karimi","MF"),("Azmoun","FW"),
                     ("Mohammadi","RB"),("Noorafkan","FW"),("Heydari","MF")],
    "Wales":        [("Bale","FW"),("Ramsey","MF"),("Allen","MF"),("Wilson","FW"),
                     ("Vaulks","MF"),("Rodon","CB"),("Mepham","CB"),("Roberts","RB"),
                     ("Davies","LB"),("Ward","GK"),("James","FW"),("Thomas","MF"),
                     ("Matondo","FW"),("Ampadu","MF"),("Norrington-Davies","LB")],
}

# ── Reputation / FIFA-ELO baseline (approximate) ─────────────────────────────
REPUTATION = {
    "Brazil": 88, "France": 90, "England": 84, "Spain": 86, "Germany": 85,
    "Argentina": 91, "Portugal": 84, "Netherlands": 83, "Belgium": 82, "Italy": 83,
    "Croatia": 79, "Uruguay": 78, "Mexico": 75, "USA": 72, "Canada": 70,
    "Japan": 74, "South Korea": 73, "Australia": 68, "Senegal": 76, "Morocco": 75,
    "Nigeria": 74, "Ghana": 70, "Ecuador": 69, "Colombia": 77, "Switzerland": 76,
    "Denmark": 78, "Poland": 76, "Serbia": 77, "Tunisia": 67, "Saudi Arabia": 65,
    "Iran": 66, "Wales": 74,
}

# ── Synthetic but realistic player stats ─────────────────────────────────────
def _pos_stats(name, pos, team):
    """Generate per-player per-90 stats informed by position & team quality."""
    rep = REPUTATION[team]
    base = rep / 100  # quality scalar

    rng = np.random.default_rng(abs(hash(name + team)) % (2**31))

    mins = int(rng.normal(1600, 500))
    mins = np.clip(mins, 400, 2700)

    if pos == "FW":
        goals    = max(0, round(rng.normal(0.45 * base, 0.15), 2))
        assists  = max(0, round(rng.normal(0.25 * base, 0.10), 2))
        xg       = max(0, round(goals + rng.normal(0, 0.05), 2))
        xa       = max(0, round(assists + rng.normal(0, 0.04), 2))
        keypasses= max(0, round(rng.normal(1.8 * base, 0.4), 2))
        prog_c   = max(0, round(rng.normal(3.0 * base, 0.8), 2))
        tackles  = max(0, round(rng.normal(0.6, 0.2), 2))
        intercepts= max(0, round(rng.normal(0.4, 0.15), 2))
    elif pos == "MF":
        goals    = max(0, round(rng.normal(0.15 * base, 0.07), 2))
        assists  = max(0, round(rng.normal(0.20 * base, 0.08), 2))
        xg       = max(0, round(goals + rng.normal(0, 0.03), 2))
        xa       = max(0, round(assists + rng.normal(0, 0.03), 2))
        keypasses= max(0, round(rng.normal(2.5 * base, 0.5), 2))
        prog_c   = max(0, round(rng.normal(4.5 * base, 1.0), 2))
        tackles  = max(0, round(rng.normal(2.0, 0.5), 2))
        intercepts= max(0, round(rng.normal(1.2, 0.4), 2))
    elif pos in ("CB", "LB", "RB"):
        goals    = max(0, round(rng.normal(0.04, 0.02), 2))
        assists  = max(0, round(rng.normal(0.06, 0.03), 2))
        xg       = max(0, round(goals + rng.normal(0, 0.01), 2))
        xa       = max(0, round(assists + rng.normal(0, 0.02), 2))
        keypasses= max(0, round(rng.normal(0.8, 0.3), 2))
        prog_c   = max(0, round(rng.normal(2.0 * (1.3 if pos in ("LB","RB") else 0.8), 0.5), 2))
        tackles  = max(0, round(rng.normal(3.0, 0.6), 2))
        intercepts= max(0, round(rng.normal(2.0, 0.5), 2))
    else:  # GK
        goals, assists, xg, xa, keypasses, prog_c = 0, 0, 0, 0, 0, 0
        tackles  = max(0, round(rng.normal(0.3, 0.1), 2))
        intercepts= max(0, round(rng.normal(0.2, 0.1), 2))

    return {
        "player": name, "team": team, "position": pos,
        "minutes": mins,
        "goals_p90": goals, "assists_p90": assists,
        "xg_p90": xg, "xa_p90": xa,
        "key_passes_p90": keypasses,
        "prog_carries_p90": prog_c,
        "tackles_p90": tackles,
        "interceptions_p90": intercepts,
    }

rows = []
for team, players in PLAYER_POOL.items():
    for (name, pos) in players:
        rows.append(_pos_stats(name, pos, team))

players_df = pd.DataFrame(rows)

print(f"✅ Player records built: {len(players_df)}")
print(f"   Teams: {players_df['team'].nunique()}")
print(players_df.groupby("position")[["goals_p90","assists_p90","xg_p90","tackles_p90"]].mean().round(3).to_string())
