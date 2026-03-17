// March Madness Bracket Types

export interface Team {
  id: number;
  name: string;
  seed: number;
  region: Region;
}

export type Region = 'East' | 'West' | 'South' | 'Midwest';

export type ConfidenceLevel =
  | 'LOCK'
  | 'VERY LIKELY'
  | 'CONFIDENT'
  | 'LIKELY'
  | 'LEAN'
  | 'TOSS-UP'
  | 'UPSET';

export interface Game {
  id: string;
  round: Round;
  region?: Region;
  teamA: Team;
  teamB: Team;
  winner: Team;
  winProbability: number;
  confidence: ConfidenceLevel;
  isUpset: boolean;
}

export type Round =
  | 'Round of 64'
  | 'Round of 32'
  | 'Sweet 16'
  | 'Elite 8'
  | 'Final Four'
  | 'Championship';

export interface RegionBracket {
  region: Region;
  games: {
    round64: Game[];
    round32: Game[];
    sweet16: Game[];
    elite8: Game;
  };
  winner: Team;
}

export interface FinalFour {
  semifinal1: Game;
  semifinal2: Game;
  championship: Game;
  champion: Team;
}

export interface ChampionshipOdds {
  team: Team;
  championshipProb: number;
  finalFourProb: number;
}

export interface BracketData {
  regions: RegionBracket[];
  finalFour: FinalFour;
  championshipOdds: ChampionshipOdds[];
  upsetWatch: Game[];
}

export function getConfidenceLevel(probability: number, isUpset: boolean): ConfidenceLevel {
  if (isUpset) return 'UPSET';
  if (probability >= 0.95) return 'LOCK';
  if (probability >= 0.90) return 'VERY LIKELY';
  if (probability >= 0.75) return 'CONFIDENT';
  if (probability >= 0.65) return 'LIKELY';
  if (probability >= 0.55) return 'LEAN';
  return 'TOSS-UP';
}

export function getConfidenceColor(confidence: ConfidenceLevel): string {
  const colors: Record<ConfidenceLevel, string> = {
    'LOCK': '#22c55e',
    'VERY LIKELY': '#4ade80',
    'CONFIDENT': '#86efac',
    'LIKELY': '#fbbf24',
    'LEAN': '#fb923c',
    'TOSS-UP': '#f87171',
    'UPSET': '#a855f7',
  };
  return colors[confidence];
}

// ────────────────────────────────────────────────────────────────
// Explainability Types
// ────────────────────────────────────────────────────────────────

export type ConvictionLevel = 'LOCK' | 'HIGH' | 'MEDIUM' | 'LOW' | 'SPLIT';

export interface FeatureImpact {
  name: string;
  value: number;
  impact: number;
}

export interface HistoricalAnalogue {
  season: number;
  teamA: string;
  teamB: string;
  teamASeed: number;
  teamBSeed: number;
  teamAWon: boolean;
  wasUpset: boolean;
  modelProb: number;
  modelCorrect: boolean;
  similarity: number;
}

export interface AnalogueStats {
  accuracy: number;
  upset_rate: number;
  avg_confidence: number;
}

export interface Explainability {
  modelProbs: {
    lr: number;
    xgb: number;
    lgbm: number;
  };
  conviction: ConvictionLevel;
  disagreement: number;
  topFeatures: FeatureImpact[];
  analogues: HistoricalAnalogue[];
  analogueStats: AnalogueStats;
}

export interface GameWithExplainability extends Game {
  explainability?: Explainability;
}

export interface ExplainabilityData {
  version: string;
  generated: string;
  totalMatchups: number;
  games: {
    gameId: string;
    teamA: { id: number; name: string; seed: number };
    teamB: { id: number; name: string; seed: number };
    ensembleProb: number;
    explainability: Explainability;
  }[];
}

export function getConvictionColor(conviction: ConvictionLevel): string {
  const colors: Record<ConvictionLevel, string> = {
    'LOCK': '#22c55e',
    'HIGH': '#4ade80',
    'MEDIUM': '#fbbf24',
    'LOW': '#fb923c',
    'SPLIT': '#f87171',
  };
  return colors[conviction];
}

export function getConvictionDescription(conviction: ConvictionLevel): string {
  const descriptions: Record<ConvictionLevel, string> = {
    'LOCK': 'All models strongly agree (>85% confidence)',
    'HIGH': 'Models agree with high confidence',
    'MEDIUM': 'Moderate agreement between models',
    'LOW': 'Models show some disagreement',
    'SPLIT': 'Models significantly disagree - uncertain prediction',
  };
  return descriptions[conviction];
}
