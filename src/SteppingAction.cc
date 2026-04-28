#include "SteppingAction.hh"

#include "DetectorConstruction.hh"
#include "EventAction.hh"

#include <G4LogicalVolume.hh>
#include <G4StepPoint.hh>
#include <G4Step.hh>
#include <G4TouchableHandle.hh>
#include <G4Track.hh>
#include <G4VProcess.hh>
#include <G4SystemOfUnits.hh>

SteppingAction::SteppingAction(const DetectorConstruction* det, EventAction* event_action)
    : fDet(det), fEventAction(event_action) {}

void SteppingAction::UserSteppingAction(const G4Step* step) {
  if (!fScoringVolume) {
    fScoringVolume = fDet->GetScoringVolume();
  }

  auto* vol = step->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
  if (vol != fScoringVolume) {
    return;
  }

  const auto edep = step->GetTotalEnergyDeposit();
  if (edep > 0.0) {
    fEventAction->AddEdep(edep);
    const auto& pos = step->GetPreStepPoint()->GetPosition();

    const auto* proc = step->GetPostStepPoint()->GetProcessDefinedStep();
    const auto proc_name = (proc ? proc->GetProcessName() : "Unknown");

    const auto* tr = step->GetTrack();
    const int track_id = tr ? tr->GetTrackID() : -1;
    const int parent_id = tr ? tr->GetParentID() : -1;

    fEventAction->AddHit(
        pos.x() / mm,
        pos.y() / mm,
        pos.z() / mm,
        edep / keV,
        track_id,
        parent_id,
        proc_name);
  }
}
