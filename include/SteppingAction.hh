#pragma once

#include <G4UserSteppingAction.hh>

class DetectorConstruction;
class EventAction;
class G4LogicalVolume;
class G4Step;

class SteppingAction final : public G4UserSteppingAction {
 public:
  SteppingAction(const DetectorConstruction* det, EventAction* event_action);
  ~SteppingAction() override = default;

  void UserSteppingAction(const G4Step* step) override;

 private:
  const DetectorConstruction* fDet = nullptr;
  EventAction* fEventAction = nullptr;
  G4LogicalVolume* fScoringVolume = nullptr;
};

