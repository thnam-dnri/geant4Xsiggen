#pragma once

#include <G4VUserDetectorConstruction.hh>

class G4LogicalVolume;
class G4VPhysicalVolume;

class DetectorConstruction final : public G4VUserDetectorConstruction {
 public:
  DetectorConstruction() = default;
  ~DetectorConstruction() override = default;

  G4VPhysicalVolume* Construct() override;

  // Used by SteppingAction to decide where to accumulate energy deposition.
  G4LogicalVolume* GetScoringVolume() const { return fScoringVolume; }

 private:
  G4LogicalVolume* fScoringVolume = nullptr;
};

