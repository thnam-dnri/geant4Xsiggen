#include "EventAction.hh"

#include <G4AnalysisManager.hh>
#include <G4Event.hh>
#include <G4GenericMessenger.hh>
#include <G4PrimaryParticle.hh>
#include <G4PrimaryVertex.hh>
#include <G4SystemOfUnits.hh>

#include <cmath>

EventAction::EventAction() {
  fMessenger = new G4GenericMessenger(this, "/siggen/save/", "Event save filters");
  fMessenger->DeclareProperty("min_edep_keV", fSaveMinEdepKeV, "Minimum total deposited energy to save (keV)");
  fMessenger->DeclareProperty("max_edep_keV", fSaveMaxEdepKeV, "Maximum total deposited energy to save (keV); <0 disables");
  fMessenger->DeclareProperty("raw_label", fSaveRawLabel, "Required raw_label to save; -1 saves any label");
}

EventAction::~EventAction() {
  delete fMessenger;
  fMessenger = nullptr;
}

void EventAction::AddHit(
    double x_mm,
    double y_mm,
    double z_mm,
    double edep_keV,
    int track_id,
    int parent_id,
    std::string process) {
  fHits.push_back(HitRow{
      .x_mm = x_mm,
      .y_mm = y_mm,
      .z_mm = z_mm,
      .edep_keV = edep_keV,
      .track_id = track_id,
      .parent_id = parent_id,
      .process = std::move(process),
  });
}

void EventAction::BeginOfEventAction(const G4Event*) {
  fEventId = -1;
  fEdep = 0.0;
  fHits.clear();
}

void EventAction::EndOfEventAction(const G4Event* event) {
  fEventId = event ? event->GetEventID() : -1;
  const double edep_keV = fEdep / keV;

  // Primary energy (keV). Assumes 1 primary gamma per event.
  double eprimary_keV = 0.0;
  if (event && event->GetNumberOfPrimaryVertex() > 0) {
    const auto* vtx = event->GetPrimaryVertex(0);
    const auto* pp = (vtx ? vtx->GetPrimary(0) : nullptr);
    if (pp) {
      eprimary_keV = pp->GetKineticEnergy() / keV;
    }
  }

  // Simple truth label based on deposited energy vs primary energy.
  // This is "ideal detector response" labeling (no resolution convolution).
  constexpr double kTolKeV = 5.0;
  int raw_label = 0;  // compton/partial by default
  if (std::abs(edep_keV - eprimary_keV) <= kTolKeV) {
    raw_label = 1;  // photopeak
  } else if (eprimary_keV > 1022.0 + kTolKeV && std::abs(edep_keV - (eprimary_keV - 511.0)) <= kTolKeV) {
    raw_label = 2;  // single escape
  } else if (eprimary_keV > 1022.0 + kTolKeV && std::abs(edep_keV - (eprimary_keV - 1022.0)) <= kTolKeV) {
    raw_label = 3;  // double escape
  }
  const int label = (raw_label == 1) ? 1 : 0;

  if (edep_keV < fSaveMinEdepKeV) {
    return;
  }
  if (fSaveMaxEdepKeV >= 0.0 && edep_keV > fSaveMaxEdepKeV) {
    return;
  }
  if (fSaveRawLabel >= 0 && raw_label != fSaveRawLabel) {
    return;
  }

  auto* man = G4AnalysisManager::Instance();
  constexpr int kEventsNtupleId = 0;
  constexpr int kHitsNtupleId = 1;

  man->FillNtupleIColumn(kEventsNtupleId, 0, fEventId);
  man->FillNtupleDColumn(kEventsNtupleId, 1, eprimary_keV);
  man->FillNtupleDColumn(kEventsNtupleId, 2, edep_keV);
  man->FillNtupleIColumn(kEventsNtupleId, 3, raw_label);
  man->FillNtupleIColumn(kEventsNtupleId, 4, label);
  man->FillNtupleIColumn(kEventsNtupleId, 5, static_cast<int>(fHits.size()));
  man->AddNtupleRow(kEventsNtupleId);

  for (const auto& h : fHits) {
    man->FillNtupleIColumn(kHitsNtupleId, 0, fEventId);
    man->FillNtupleDColumn(kHitsNtupleId, 1, h.x_mm);
    man->FillNtupleDColumn(kHitsNtupleId, 2, h.y_mm);
    man->FillNtupleDColumn(kHitsNtupleId, 3, h.z_mm);
    man->FillNtupleDColumn(kHitsNtupleId, 4, h.edep_keV);
    man->FillNtupleIColumn(kHitsNtupleId, 5, h.track_id);
    man->FillNtupleIColumn(kHitsNtupleId, 6, h.parent_id);
    man->FillNtupleSColumn(kHitsNtupleId, 7, h.process);
    man->AddNtupleRow(kHitsNtupleId);
  }
}
