import type { Team, Region, Game, ChampionshipOdds, BracketData } from './types';
import { getConfidenceLevel } from './types';

// Helper to create teams
const team = (id: number, name: string, seed: number, region: Region): Team => ({
  id, name, seed, region
});

// Helper to create games
const game = (
  id: string,
  round: Game['round'],
  teamA: Team,
  teamB: Team,
  winner: Team,
  winProbability: number,
  region?: Region
): Game => {
  const isUpset = winner.seed > (winner === teamA ? teamB.seed : teamA.seed);
  return {
    id,
    round,
    region,
    teamA,
    teamB,
    winner,
    winProbability,
    confidence: getConfidenceLevel(winProbability, isUpset),
    isUpset,
  };
};

// ============== EAST REGION ==============
const eastTeams = {
  duke: team(1181, 'Duke', 1, 'East'),
  siena: team(1, 'Siena', 16, 'East'),
  ohioSt: team(1326, 'Ohio St', 8, 'East'),
  tcu: team(2, 'TCU', 9, 'East'),
  stJohns: team(1385, 'St John\'s', 5, 'East'),
  northernIowa: team(3, 'Northern Iowa', 12, 'East'),
  kansas: team(1242, 'Kansas', 4, 'East'),
  calBaptist: team(4, 'Cal Baptist', 13, 'East'),
  louisville: team(1257, 'Louisville', 6, 'East'),
  southFlorida: team(5, 'South Florida', 11, 'East'),
  michiganSt: team(1277, 'Michigan St', 3, 'East'),
  nDakotaSt: team(6, 'N Dakota St', 14, 'East'),
  ucla: team(1417, 'UCLA', 7, 'East'),
  ucf: team(7, 'UCF', 10, 'East'),
  connecticut: team(1163, 'Connecticut', 2, 'East'),
  furman: team(8, 'Furman', 15, 'East'),
};

const eastRound64: Game[] = [
  game('E1', 'Round of 64', eastTeams.duke, eastTeams.siena, eastTeams.duke, 0.992, 'East'),
  game('E2', 'Round of 64', eastTeams.ohioSt, eastTeams.tcu, eastTeams.ohioSt, 0.584, 'East'),
  game('E3', 'Round of 64', eastTeams.stJohns, eastTeams.northernIowa, eastTeams.stJohns, 0.721, 'East'),
  game('E4', 'Round of 64', eastTeams.kansas, eastTeams.calBaptist, eastTeams.kansas, 0.885, 'East'),
  game('E5', 'Round of 64', eastTeams.louisville, eastTeams.southFlorida, eastTeams.louisville, 0.653, 'East'),
  game('E6', 'Round of 64', eastTeams.michiganSt, eastTeams.nDakotaSt, eastTeams.michiganSt, 0.941, 'East'),
  game('E7', 'Round of 64', eastTeams.ucla, eastTeams.ucf, eastTeams.ucla, 0.548, 'East'),
  game('E8', 'Round of 64', eastTeams.connecticut, eastTeams.furman, eastTeams.connecticut, 0.967, 'East'),
];

const eastRound32: Game[] = [
  game('E9', 'Round of 32', eastTeams.duke, eastTeams.ohioSt, eastTeams.duke, 0.812, 'East'),
  game('E10', 'Round of 32', eastTeams.stJohns, eastTeams.kansas, eastTeams.kansas, 0.625, 'East'),
  game('E11', 'Round of 32', eastTeams.louisville, eastTeams.michiganSt, eastTeams.louisville, 0.528, 'East'),
  game('E12', 'Round of 32', eastTeams.ucla, eastTeams.connecticut, eastTeams.connecticut, 0.714, 'East'),
];

const eastSweet16: Game[] = [
  game('E13', 'Sweet 16', eastTeams.duke, eastTeams.kansas, eastTeams.duke, 0.687, 'East'),
  game('E14', 'Sweet 16', eastTeams.louisville, eastTeams.connecticut, eastTeams.connecticut, 0.631, 'East'),
];

const eastElite8 = game('E15', 'Elite 8', eastTeams.duke, eastTeams.connecticut, eastTeams.duke, 0.589, 'East');

// ============== WEST REGION ==============
const westTeams = {
  arizona: team(1112, 'Arizona', 1, 'West'),
  liuBrooklyn: team(10, 'LIU Brooklyn', 16, 'West'),
  villanova: team(1437, 'Villanova', 8, 'West'),
  utahSt: team(11, 'Utah St', 9, 'West'),
  wisconsin: team(12, 'Wisconsin', 5, 'West'),
  highPoint: team(13, 'High Point', 12, 'West'),
  arkansas: team(1116, 'Arkansas', 4, 'West'),
  hawaii: team(14, 'Hawaii', 13, 'West'),
  byu: team(1140, 'BYU', 6, 'West'),
  texas: team(15, 'Texas', 11, 'West'),
  gonzaga: team(1211, 'Gonzaga', 3, 'West'),
  kennesaw: team(16, 'Kennesaw', 14, 'West'),
  miamiFL: team(1274, 'Miami FL', 7, 'West'),
  missouri: team(17, 'Missouri', 10, 'West'),
  purdue: team(1345, 'Purdue', 2, 'West'),
  queensNC: team(18, 'Queens NC', 15, 'West'),
};

const westRound64: Game[] = [
  game('W1', 'Round of 64', westTeams.arizona, westTeams.liuBrooklyn, westTeams.arizona, 0.995, 'West'),
  game('W2', 'Round of 64', westTeams.villanova, westTeams.utahSt, westTeams.utahSt, 0.513, 'West'),
  game('W3', 'Round of 64', westTeams.wisconsin, westTeams.highPoint, westTeams.highPoint, 0.508, 'West'),
  game('W4', 'Round of 64', westTeams.arkansas, westTeams.hawaii, westTeams.arkansas, 0.852, 'West'),
  game('W5', 'Round of 64', westTeams.byu, westTeams.texas, westTeams.byu, 0.591, 'West'),
  game('W6', 'Round of 64', westTeams.gonzaga, westTeams.kennesaw, westTeams.gonzaga, 0.958, 'West'),
  game('W7', 'Round of 64', westTeams.miamiFL, westTeams.missouri, westTeams.miamiFL, 0.562, 'West'),
  game('W8', 'Round of 64', westTeams.purdue, westTeams.queensNC, westTeams.purdue, 0.973, 'West'),
];

const westRound32: Game[] = [
  game('W9', 'Round of 32', westTeams.arizona, westTeams.utahSt, westTeams.arizona, 0.873, 'West'),
  game('W10', 'Round of 32', westTeams.highPoint, westTeams.arkansas, westTeams.arkansas, 0.764, 'West'),
  game('W11', 'Round of 32', westTeams.byu, westTeams.gonzaga, westTeams.gonzaga, 0.689, 'West'),
  game('W12', 'Round of 32', westTeams.miamiFL, westTeams.purdue, westTeams.purdue, 0.662, 'West'),
];

const westSweet16: Game[] = [
  game('W13', 'Sweet 16', westTeams.arizona, westTeams.arkansas, westTeams.arizona, 0.791, 'West'),
  game('W14', 'Sweet 16', westTeams.gonzaga, westTeams.purdue, westTeams.gonzaga, 0.543, 'West'),
];

const westElite8 = game('W15', 'Elite 8', westTeams.arizona, westTeams.gonzaga, westTeams.arizona, 0.674, 'West');

// ============== SOUTH REGION ==============
const southTeams = {
  florida: team(1196, 'Florida', 1, 'South'),
  prairieView: team(20, 'Prairie View', 16, 'South'),
  clemson: team(21, 'Clemson', 8, 'South'),
  iowa: team(1234, 'Iowa', 9, 'South'),
  vanderbilt: team(1435, 'Vanderbilt', 5, 'South'),
  mcneese: team(1270, 'McNeese St', 12, 'South'),
  nebraska: team(1304, 'Nebraska', 4, 'South'),
  troy: team(22, 'Troy', 13, 'South'),
  northCarolina: team(1314, 'North Carolina', 6, 'South'),
  vcu: team(23, 'VCU', 11, 'South'),
  illinois: team(1228, 'Illinois', 3, 'South'),
  penn: team(24, 'Penn', 14, 'South'),
  stMarys: team(1388, 'St Mary\'s CA', 7, 'South'),
  texasAM: team(25, 'Texas A&M', 10, 'South'),
  houston: team(1222, 'Houston', 2, 'South'),
  idaho: team(26, 'Idaho', 15, 'South'),
};

const southRound64: Game[] = [
  game('S1', 'Round of 64', southTeams.florida, southTeams.prairieView, southTeams.florida, 0.994, 'South'),
  game('S2', 'Round of 64', southTeams.clemson, southTeams.iowa, southTeams.iowa, 0.521, 'South'),
  game('S3', 'Round of 64', southTeams.vanderbilt, southTeams.mcneese, southTeams.vanderbilt, 0.738, 'South'),
  game('S4', 'Round of 64', southTeams.nebraska, southTeams.troy, southTeams.nebraska, 0.869, 'South'),
  game('S5', 'Round of 64', southTeams.northCarolina, southTeams.vcu, southTeams.northCarolina, 0.647, 'South'),
  game('S6', 'Round of 64', southTeams.illinois, southTeams.penn, southTeams.illinois, 0.952, 'South'),
  game('S7', 'Round of 64', southTeams.stMarys, southTeams.texasAM, southTeams.stMarys, 0.554, 'South'),
  game('S8', 'Round of 64', southTeams.houston, southTeams.idaho, southTeams.houston, 0.981, 'South'),
];

const southRound32: Game[] = [
  game('S9', 'Round of 32', southTeams.florida, southTeams.iowa, southTeams.florida, 0.836, 'South'),
  game('S10', 'Round of 32', southTeams.vanderbilt, southTeams.nebraska, southTeams.nebraska, 0.578, 'South'),
  game('S11', 'Round of 32', southTeams.northCarolina, southTeams.illinois, southTeams.illinois, 0.664, 'South'),
  game('S12', 'Round of 32', southTeams.stMarys, southTeams.houston, southTeams.houston, 0.729, 'South'),
];

const southSweet16: Game[] = [
  game('S13', 'Sweet 16', southTeams.florida, southTeams.nebraska, southTeams.florida, 0.742, 'South'),
  game('S14', 'Sweet 16', southTeams.illinois, southTeams.houston, southTeams.illinois, 0.538, 'South'),
];

const southElite8 = game('S15', 'Elite 8', southTeams.florida, southTeams.illinois, southTeams.florida, 0.615, 'South');

// ============== MIDWEST REGION ==============
const midwestTeams = {
  michigan: team(1276, 'Michigan', 1, 'Midwest'),
  umbc: team(30, 'UMBC', 16, 'Midwest'),
  georgia: team(1208, 'Georgia', 8, 'Midwest'),
  stLouis: team(1387, 'St Louis', 9, 'Midwest'),
  texasTech: team(1403, 'Texas Tech', 5, 'Midwest'),
  akron: team(1103, 'Akron', 12, 'Midwest'),
  alabama: team(1104, 'Alabama', 4, 'Midwest'),
  hofstra: team(31, 'Hofstra', 13, 'Midwest'),
  tennessee: team(1397, 'Tennessee', 6, 'Midwest'),
  miamiOH: team(32, 'Miami OH', 11, 'Midwest'),
  virginia: team(1438, 'Virginia', 3, 'Midwest'),
  wrightSt: team(33, 'Wright St', 14, 'Midwest'),
  kentucky: team(1246, 'Kentucky', 7, 'Midwest'),
  santaClara: team(1365, 'Santa Clara', 10, 'Midwest'),
  iowaSt: team(1235, 'Iowa St', 2, 'Midwest'),
  tennesseeSt: team(34, 'Tennessee St', 15, 'Midwest'),
};

const midwestRound64: Game[] = [
  game('M1', 'Round of 64', midwestTeams.michigan, midwestTeams.umbc, midwestTeams.michigan, 0.993, 'Midwest'),
  game('M2', 'Round of 64', midwestTeams.georgia, midwestTeams.stLouis, midwestTeams.georgia, 0.542, 'Midwest'),
  game('M3', 'Round of 64', midwestTeams.texasTech, midwestTeams.akron, midwestTeams.texasTech, 0.784, 'Midwest'),
  game('M4', 'Round of 64', midwestTeams.alabama, midwestTeams.hofstra, midwestTeams.alabama, 0.871, 'Midwest'),
  game('M5', 'Round of 64', midwestTeams.tennessee, midwestTeams.miamiOH, midwestTeams.tennessee, 0.693, 'Midwest'),
  game('M6', 'Round of 64', midwestTeams.virginia, midwestTeams.wrightSt, midwestTeams.virginia, 0.937, 'Midwest'),
  game('M7', 'Round of 64', midwestTeams.kentucky, midwestTeams.santaClara, midwestTeams.santaClara, 0.506, 'Midwest'),
  game('M8', 'Round of 64', midwestTeams.iowaSt, midwestTeams.tennesseeSt, midwestTeams.iowaSt, 0.978, 'Midwest'),
];

const midwestRound32: Game[] = [
  game('M9', 'Round of 32', midwestTeams.michigan, midwestTeams.georgia, midwestTeams.michigan, 0.849, 'Midwest'),
  game('M10', 'Round of 32', midwestTeams.texasTech, midwestTeams.alabama, midwestTeams.alabama, 0.583, 'Midwest'),
  game('M11', 'Round of 32', midwestTeams.tennessee, midwestTeams.virginia, midwestTeams.virginia, 0.607, 'Midwest'),
  game('M12', 'Round of 32', midwestTeams.santaClara, midwestTeams.iowaSt, midwestTeams.iowaSt, 0.772, 'Midwest'),
];

const midwestSweet16: Game[] = [
  game('M13', 'Sweet 16', midwestTeams.michigan, midwestTeams.alabama, midwestTeams.michigan, 0.718, 'Midwest'),
  game('M14', 'Sweet 16', midwestTeams.virginia, midwestTeams.iowaSt, midwestTeams.iowaSt, 0.556, 'Midwest'),
];

const midwestElite8 = game('M15', 'Elite 8', midwestTeams.michigan, midwestTeams.iowaSt, midwestTeams.michigan, 0.653, 'Midwest');

// ============== FINAL FOUR ==============
const semifinal1 = game('FF1', 'Final Four', eastTeams.duke, westTeams.arizona, westTeams.arizona, 0.592);
const semifinal2 = game('FF2', 'Final Four', southTeams.florida, midwestTeams.michigan, midwestTeams.michigan, 0.578);
const championship = game('CHAMP', 'Championship', westTeams.arizona, midwestTeams.michigan, westTeams.arizona, 0.554);

// ============== CHAMPIONSHIP ODDS ==============
const championshipOdds: ChampionshipOdds[] = [
  { team: westTeams.arizona, championshipProb: 0.272, finalFourProb: 0.684 },
  { team: midwestTeams.michigan, championshipProb: 0.214, finalFourProb: 0.564 },
  { team: eastTeams.duke, championshipProb: 0.183, finalFourProb: 0.621 },
  { team: southTeams.florida, championshipProb: 0.101, finalFourProb: 0.422 },
  { team: southTeams.illinois, championshipProb: 0.060, finalFourProb: 0.275 },
  { team: southTeams.houston, championshipProb: 0.059, finalFourProb: 0.175 },
  { team: westTeams.gonzaga, championshipProb: 0.035, finalFourProb: 0.181 },
  { team: eastTeams.connecticut, championshipProb: 0.015, finalFourProb: 0.135 },
  { team: midwestTeams.iowaSt, championshipProb: 0.015, finalFourProb: 0.158 },
  { team: southTeams.nebraska, championshipProb: 0.009, finalFourProb: 0.081 },
  { team: westTeams.purdue, championshipProb: 0.008, finalFourProb: 0.061 },
  { team: eastTeams.michiganSt, championshipProb: 0.006, finalFourProb: 0.095 },
  { team: midwestTeams.virginia, championshipProb: 0.005, finalFourProb: 0.088 },
  { team: westTeams.arkansas, championshipProb: 0.003, finalFourProb: 0.044 },
  { team: midwestTeams.alabama, championshipProb: 0.003, finalFourProb: 0.030 },
];

// ============== UPSET WATCH ==============
const upsetWatch: Game[] = [
  westRound64[2], // High Point over Wisconsin
  midwestRound64[6], // Santa Clara over Kentucky
  westRound64[1], // Utah St over Villanova (toss-up)
  southRound64[1], // Iowa over Clemson (toss-up)
];

// ============== EXPORT BRACKET DATA ==============
export const bracketData: BracketData = {
  regions: [
    {
      region: 'East',
      games: {
        round64: eastRound64,
        round32: eastRound32,
        sweet16: eastSweet16,
        elite8: eastElite8,
      },
      winner: eastTeams.duke,
    },
    {
      region: 'West',
      games: {
        round64: westRound64,
        round32: westRound32,
        sweet16: westSweet16,
        elite8: westElite8,
      },
      winner: westTeams.arizona,
    },
    {
      region: 'South',
      games: {
        round64: southRound64,
        round32: southRound32,
        sweet16: southSweet16,
        elite8: southElite8,
      },
      winner: southTeams.florida,
    },
    {
      region: 'Midwest',
      games: {
        round64: midwestRound64,
        round32: midwestRound32,
        sweet16: midwestSweet16,
        elite8: midwestElite8,
      },
      winner: midwestTeams.michigan,
    },
  ],
  finalFour: {
    semifinal1,
    semifinal2,
    championship,
    champion: westTeams.arizona,
  },
  championshipOdds,
  upsetWatch,
};
